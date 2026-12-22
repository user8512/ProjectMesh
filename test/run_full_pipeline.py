import argparse
import ctypes
import json
import platform
import shutil
import subprocess
import threading
import time
from pathlib import Path


def run_command(cmd, cwd, capture=False, echo=True, print_captured=True):
    if echo:
        print("[run]", " ".join(str(x) for x in cmd))
    if capture:
        result = subprocess.run(
            cmd,
            cwd=cwd,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if print_captured:
            print(result.stdout, end="")
        return result.stdout

    subprocess.run(cmd, cwd=cwd, check=True)
    return ""


def timed_run_command(cmd, cwd, capture=False, echo=True, print_captured=True):
    begin = time.perf_counter()
    output = run_command(
        cmd,
        cwd=cwd,
        capture=capture,
        echo=echo,
        print_captured=print_captured,
    )
    elapsed_ms = (time.perf_counter() - begin) * 1000.0
    return output, elapsed_ms


def _process_memory_bytes_windows(pid):
    class ProcessMemoryCountersEx(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    process_query_limited_information = 0x1000
    process_vm_read = 0x0010
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_bool, ctypes.c_ulong]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_bool
    psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ProcessMemoryCountersEx),
        ctypes.c_ulong,
    ]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_bool
    handle = kernel32.OpenProcess(
        process_query_limited_information | process_vm_read,
        False,
        int(pid),
    )
    if not handle:
        return None

    try:
        counters = ProcessMemoryCountersEx()
        counters.cb = ctypes.sizeof(counters)
        ok = psapi.GetProcessMemoryInfo(
            handle,
            ctypes.byref(counters),
            counters.cb,
        )
        if not ok:
            return None
        return {
            "working_set": int(counters.WorkingSetSize),
            "peak_working_set": int(counters.PeakWorkingSetSize),
            "private": int(counters.PrivateUsage),
            "peak_pagefile": int(counters.PeakPagefileUsage),
        }
    finally:
        kernel32.CloseHandle(handle)


def _process_memory_bytes_procfs(pid):
    status_path = Path("/proc") / str(pid) / "status"
    if not status_path.exists():
        return None
    values = {}
    for line in status_path.read_text(errors="ignore").splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        parts = value.strip().split()
        if len(parts) >= 2 and parts[1] == "kB":
            values[key] = int(parts[0]) * 1024
    if not values:
        return None
    return {
        "working_set": values.get("VmRSS"),
        "peak_working_set": values.get("VmHWM"),
        "private": values.get("VmData"),
        "peak_pagefile": values.get("VmPeak"),
    }


def process_memory_bytes(pid):
    if platform.system() == "Windows":
        return _process_memory_bytes_windows(pid)
    return _process_memory_bytes_procfs(pid)


def process_gpu_memory_mib(pid):
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return None
    if result.returncode != 0:
        return None

    total = 0
    found = False
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            item_pid = int(parts[0])
            used_mib = int(parts[1].split()[0])
        except ValueError:
            continue
        if item_pid == pid:
            total += used_mib
            found = True
    return total if found else 0


def total_gpu_memory_used_mib():
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return None
    if result.returncode != 0:
        return None

    total = 0
    found = False
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            total += int(parts[1].split()[0])
        except ValueError:
            continue
        found = True
    return total if found else None


def empty_memory_metrics(enabled=False, sample_interval_s=0.5):
    return {
        "enabled": enabled,
        "sample_interval_s": sample_interval_s,
        "samples": 0,
        "peak_cpu_working_set_mb": None,
        "peak_cpu_private_mb": None,
        "peak_gpu_used_mb": None,
        "peak_gpu_total_delta_mb": None,
        "gpu_memory_source": None,
        "gpu_monitor": "nvidia-smi per-process query with total-memory fallback",
    }


def _bytes_to_mb(value):
    return None if value is None else value / (1024.0 * 1024.0)


def timed_run_command_with_memory(
    cmd,
    cwd,
    capture=False,
    echo=True,
    print_captured=True,
    sample_interval_s=0.5,
    timeout_s=None,
):
    if echo:
        print("[run]", " ".join(str(x) for x in cmd))

    stdout_pipe = subprocess.PIPE if capture else None
    stderr_pipe = subprocess.STDOUT if capture else None
    baseline_gpu_total = total_gpu_memory_used_mib()
    begin = time.perf_counter()
    process = subprocess.Popen(
        cmd,
        cwd=cwd,
        text=True,
        stdout=stdout_pipe,
        stderr=stderr_pipe,
    )

    stop_event = threading.Event()
    metrics = empty_memory_metrics(True, sample_interval_s)
    peak_working_set = 0
    peak_private = 0
    peak_gpu_process = None
    peak_gpu_total_delta = None

    def monitor():
        nonlocal peak_working_set, peak_private, peak_gpu_process, peak_gpu_total_delta
        interval = max(0.05, float(sample_interval_s))
        while not stop_event.is_set():
            mem = process_memory_bytes(process.pid)
            if mem is not None:
                working_set = mem.get("peak_working_set") or mem.get("working_set") or 0
                private = mem.get("private") or 0
                peak_working_set = max(peak_working_set, int(working_set))
                peak_private = max(peak_private, int(private))
            gpu = process_gpu_memory_mib(process.pid)
            if gpu is not None and gpu > 0:
                peak_gpu_process = gpu if peak_gpu_process is None else max(peak_gpu_process, gpu)
            total_gpu = total_gpu_memory_used_mib()
            if total_gpu is not None and baseline_gpu_total is not None:
                delta = max(0, total_gpu - baseline_gpu_total)
                peak_gpu_total_delta = (
                    delta if peak_gpu_total_delta is None else max(peak_gpu_total_delta, delta)
                )
            metrics["samples"] += 1
            stop_event.wait(interval)

    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()
    try:
        output, _ = process.communicate(timeout=timeout_s)
        elapsed_ms = (time.perf_counter() - begin) * 1000.0
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        raise
    finally:
        stop_event.set()
        monitor_thread.join(timeout=max(1.0, sample_interval_s * 2.0))

    output = output or ""
    metrics["peak_cpu_working_set_mb"] = _bytes_to_mb(peak_working_set) if peak_working_set else None
    metrics["peak_cpu_private_mb"] = _bytes_to_mb(peak_private) if peak_private else None
    metrics["peak_gpu_total_delta_mb"] = peak_gpu_total_delta
    if peak_gpu_process is not None:
        metrics["peak_gpu_used_mb"] = peak_gpu_process
        metrics["gpu_memory_source"] = "per-process"
    elif peak_gpu_total_delta is not None:
        metrics["peak_gpu_used_mb"] = peak_gpu_total_delta
        metrics["gpu_memory_source"] = "total-device-delta"
    if print_captured and output:
        print(output, end="")
    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, cmd, output=output)
    return output, elapsed_ms, metrics


def configure_command(build_dir, build_viewer=None):
    cmd = ["cmake", "-S", ".", "-B", str(build_dir)]
    if build_viewer is not None:
        cmd.append(f"-DPROJECTMESH_BUILD_VIEWER={'ON' if build_viewer else 'OFF'}")
    if not (build_dir / "CMakeCache.txt").exists() and Path("D:/CUDA").exists():
        cmd += ["-DCUDAToolkit_ROOT=D:/CUDA", "-T", r"cuda=D:\CUDA"]
    return cmd


def executable_path(build_dir, config):
    candidates = [
        build_dir / config / "meshblock_test.exe",
        build_dir / "meshblock_test.exe",
        build_dir / "Debug" / "meshblock_test.exe",
        build_dir / "Release" / "meshblock_test.exe",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def clean_path(path):
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def parse_timing(output):
    timings = {}
    for line in output.splitlines():
        stripped = line.strip()
        if ":" not in stripped or " ms" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        value = value.strip().split()[0]
        try:
            timings[key] = float(value)
        except ValueError:
            pass
    return timings


def user_compute_wall_ms(executable_wall_ms, timings):
    excluded = 0.0
    for key in ("write subdivided mesh", "write smoothed mesh", "write source mesh", "write blocks"):
        value = timings.get(key)
        if value is not None:
            excluded += value
    # The C++ executable now skips source mesh output by default. If optional
    # output is enabled, subtract only the measured output phases.
    return max(0.0, executable_wall_ms - excluded)


def parse_mesh_sizes(output):
    mesh_size = {}
    subdivided_size = {}
    smoothed_size = {}
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith("source vertices:"):
            mesh_size["vertices"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("source cells:"):
            mesh_size["cells"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("subdivided vertices:"):
            subdivided_size["vertices"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("subdivided cells:"):
            subdivided_size["cells"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("smoothed vertices:"):
            smoothed_size["vertices"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("smoothed cells:"):
            smoothed_size["cells"] = int(stripped.split(":", 1)[1].strip())
    return mesh_size, subdivided_size, smoothed_size


def parse_level_timings(output, single_level_ms=None):
    levels = []
    for line in output.splitlines():
        label, separator, value = line.strip().partition(":")
        if not separator or not label.startswith("subdivision level ") or not value.endswith(" ms"):
            continue
        level = label[len("subdivision level "):]
        if level.isdigit():
            levels.append({"level": int(level), "subdivision_ms": float(value[:-3])})
    if not levels and single_level_ms is not None:
        levels.append({"level": 1, "subdivision_ms": single_level_ms})
    return levels


def print_memory_summary(memory_metrics):
    if not memory_metrics or not memory_metrics.get("enabled"):
        return
    print("Memory")
    peak_cpu = memory_metrics.get("peak_cpu_working_set_mb")
    if peak_cpu is not None:
        print(f"  peak CPU working set: {peak_cpu:.1f} MB")
    peak_private = memory_metrics.get("peak_cpu_private_mb")
    if peak_private is not None:
        print(f"  peak CPU private: {peak_private:.1f} MB")
    peak_gpu = memory_metrics.get("peak_gpu_used_mb")
    if peak_gpu is not None:
        source = memory_metrics.get("gpu_memory_source")
        suffix = f" ({source})" if source else ""
        print(f"  peak GPU memory: {peak_gpu} MiB{suffix}")
    total_delta = memory_metrics.get("peak_gpu_total_delta_mb")
    if total_delta is not None and memory_metrics.get("gpu_memory_source") != "total-device-delta":
        print(f"  peak GPU total delta: {total_delta} MiB")
    print(f"  samples: {memory_metrics.get('samples', 0)}")


def print_concise_timing(mesh_size, subdivided_size, smoothed_size, timings, wall_timings,
                         level_timings, detail_path, memory_metrics=None):
    if mesh_size:
        print("Mesh")
        if "vertices" in mesh_size:
            print(f"  vertices: {mesh_size['vertices']}")
        if "cells" in mesh_size:
            print(f"  cells: {mesh_size['cells']}")
    if subdivided_size:
        print("Subdivided Mesh")
        if "vertices" in subdivided_size:
            print(f"  vertices: {subdivided_size['vertices']}")
        if "cells" in subdivided_size:
            print(f"  cells: {subdivided_size['cells']}")
    if smoothed_size:
        print("Smoothed Mesh")
        if "vertices" in smoothed_size:
            print(f"  vertices: {smoothed_size['vertices']}")
        if "cells" in smoothed_size:
            print(f"  cells: {smoothed_size['cells']}")
    print("Timing")
    for key in ("read mesh", "clustering", "smooth mesh", "subdivide mesh"):
        value = timings.get(key)
        if value is not None:
            print(f"  {key}: {value} ms")
    user_compute = wall_timings.get("user compute")
    if user_compute is not None:
        print(f"  user compute wall: {user_compute:.3f} ms")
    for item in level_timings:
        print(f"  subdivision level {item['level']}: {item['subdivision_ms']:.3f} ms")
    print_memory_summary(memory_metrics)
    print(f"[detail] {detail_path}")


def parse_blocks(output):
    blocks = []
    for line in output.splitlines():
        stripped = line.strip()
        if not stripped.startswith("block "):
            continue
        parts = stripped.replace(",", "").split()
        if len(parts) < 2 or not parts[1].rstrip(":").isdigit():
            continue
        block = {"id": int(parts[1].rstrip(":"))}
        for part in parts[2:]:
            if "=" not in part:
                continue
            key, value = part.split("=", 1)
            if key == "validation":
                block[key] = value
            else:
                block[key] = int(value)
        blocks.append(block)
    return blocks


def main():
    script_begin = time.perf_counter()
    parser = argparse.ArgumentParser(
        description="Run mesh read, clustering, and single- or multilevel CC subdivision."
    )
    parser.add_argument("mesh", help="Input .mesh path, e.g. input/rockerarm_subdiv_2.mesh")
    parser.add_argument(
        "-k",
        "--clusters",
        default="auto",
        help="Number of clustering blocks. Use 'auto' to choose ceil(cells / target-cells-per-block).",
    )
    parser.add_argument(
        "--target-cells-per-block",
        type=int,
        default=200000,
        help="Adaptive clustering target used when --clusters=auto.",
    )
    parser.add_argument(
        "--single-block-max-cells",
        type=int,
        default=2000000,
        help="Use one block in auto mode up to this cell count. Use 0 to always partition by target.",
    )
    parser.add_argument(
        "--subdivision-levels",
        type=int,
        default=1,
        help="Number of consecutive CC subdivision levels. Default: 1.",
    )
    parser.add_argument(
        "--write-subdiv",
        action="store_true",
        help="Write the final subdivided global mesh under output/.",
    )
    parser.add_argument(
        "--profile-smooth",
        action="store_true",
        help="Run Laplacian smoothing timing on the input mesh.",
    )
    parser.add_argument(
        "--write-smooth",
        action="store_true",
        help="Write the smoothed global mesh under output/.",
    )
    parser.add_argument(
        "--smooth-iterations",
        type=int,
        default=1,
        help="Number of Laplacian smoothing iterations.",
    )
    parser.add_argument(
        "--smooth-lambda",
        type=float,
        default=0.5,
        help="Laplacian smoothing relaxation factor.",
    )
    parser.add_argument(
        "--smooth-move-boundary",
        action="store_true",
        help="Move physical boundary vertices during smoothing. Defaults to preserving them.",
    )
    parser.add_argument(
        "--write-source",
        action="store_true",
        help="Write source.mesh. Disabled by default because it is output overhead, not compute time.",
    )
    parser.add_argument(
        "--write-blocks",
        action="store_true",
        help="Write clustered block meshes and core/ribbon label files under output/blocks.",
    )
    parser.add_argument(
        "--profile-subdiv",
        action="store_true",
        help="Compatibility flag. CC subdivision profiling is enabled by default.",
    )
    parser.add_argument(
        "--no-profile-subdiv",
        action="store_true",
        help="Skip CC subdivision and only run read/clustering.",
    )
    parser.add_argument(
        "--cluster-only",
        action="store_true",
        help="Build clustered raw blocks and report timing without writing blocks or running subdivision.",
    )
    parser.add_argument(
        "--no-subdiv-output",
        action="store_true",
        help="Run subdivision timing but skip writing after_subdiv.mesh.",
    )
    parser.add_argument("--build-dir", default=None, help="Override CMake build directory.")
    parser.add_argument(
        "--output-root",
        default=None,
        help="Override output directory. Defaults to output/<input_stem> or output/<input_stem>_levels_<N>.",
    )
    parser.add_argument("--config", default="Release", help="CMake config for multi-config generators.")
    parser.add_argument("--skip-build", action="store_true", help="Skip CMake configure/build.")
    parser.add_argument("--keep-output", action="store_true", help="Do not remove previous output files first.")
    parser.add_argument(
        "--profile-memory",
        action="store_true",
        help="Sample peak process memory and per-process NVIDIA GPU memory for meshblock_test only.",
    )
    parser.add_argument(
        "--memory-sample-interval",
        type=float,
        default=0.5,
        help="Seconds between memory samples when --profile-memory is enabled.",
    )
    args = parser.parse_args()
    if not 1 <= args.subdivision_levels < 2**32:
        parser.error("--subdivision-levels must be between 1 and 4294967295")

    root = Path(__file__).resolve().parents[1]
    input_path = Path(args.mesh)
    input_stem = input_path.stem
    output_case = input_stem if args.subdivision_levels == 1 else f"{input_stem}_levels_{args.subdivision_levels}"
    output_root = Path(args.output_root) if args.output_root is not None else root / "output" / output_case
    if not output_root.is_absolute():
        output_root = root / output_root
    blocks_dir = output_root / "blocks"
    output_mesh = output_root / "source.mesh"
    subdiv_mesh = output_root / "after_subdiv.mesh"
    smooth_mesh = output_root / "after_smooth.mesh"
    log_path = output_root / "pipeline.log"
    detail_path = output_root / "timing_detail.txt"
    build_log_path = output_root / "build.log"
    summary_path = output_root / "summary.json"

    build_dir = root / (args.build_dir or "build")

    output_root.mkdir(parents=True, exist_ok=True)
    if not args.keep_output:
        clean_path(output_mesh)
        if args.write_blocks:
            clean_path(blocks_dir)
        clean_path(subdiv_mesh)
        clean_path(smooth_mesh)
        clean_path(log_path)
        clean_path(detail_path)
        clean_path(build_log_path)
        clean_path(summary_path)

    if not args.skip_build:
        configure_output, configure_wall_ms = timed_run_command(
            configure_command(build_dir),
            cwd=root,
            capture=True,
            echo=False,
            print_captured=False,
        )
        build_output, build_wall_ms = timed_run_command(
            ["cmake", "--build", str(build_dir), "--config", args.config],
            cwd=root,
            capture=True,
            echo=False,
            print_captured=False,
        )
        build_log_path.write_text(configure_output + build_output, encoding="utf-8")
    else:
        configure_wall_ms = None
        build_wall_ms = None

    exe = executable_path(build_dir, args.config)
    if not exe.exists():
        raise SystemExit(f"meshblock_test executable not found: {exe}")

    cmd = [
        str(exe),
        str(input_path),
        str(output_mesh),
        str(blocks_dir),
        str(args.clusters),
        "--target-cells-per-block",
        str(args.target_cells_per_block),
        "--single-block-max-cells",
        str(args.single_block_max_cells),
    ]
    if args.write_source:
        cmd += ["--write-source"]
    if args.write_blocks:
        cmd += ["--write-blocks"]
    if args.cluster_only:
        cmd += ["--cluster-only"]
    run_subdivision = not args.no_profile_subdiv and not args.cluster_only
    run_smoothing = (args.profile_smooth or args.write_smooth) and not args.cluster_only
    if run_smoothing:
        cmd += [
            "--profile-smooth",
            "--smooth-iterations",
            str(args.smooth_iterations),
            "--smooth-lambda",
            str(args.smooth_lambda),
            "--smooth-output",
            str(smooth_mesh),
        ]
        if args.write_smooth:
            cmd += ["--smooth"]
        else:
            cmd += ["--no-smooth-output"]
        if args.smooth_move_boundary:
            cmd += ["--smooth-move-boundary"]
    if args.write_subdiv or run_subdivision:
        if run_subdivision:
            cmd += ["--profile-subdivide"]
        if args.no_subdiv_output:
            cmd += ["--no-subdivide-output"]
        if args.write_subdiv:
            cmd += ["--subdivide"]
        cmd += [
            "--subdivision-levels",
            str(args.subdivision_levels),
            "--subdivide-output",
            str(subdiv_mesh),
        ]

    if args.profile_memory:
        output, executable_wall_ms, memory_metrics = timed_run_command_with_memory(
            cmd,
            cwd=root,
            capture=True,
            echo=False,
            print_captured=False,
            sample_interval_s=args.memory_sample_interval,
        )
    else:
        output, executable_wall_ms = timed_run_command(
            cmd,
            cwd=root,
            capture=True,
            echo=False,
            print_captured=False,
        )
        memory_metrics = empty_memory_metrics(False, args.memory_sample_interval)
    log_path.write_text(output, encoding="utf-8")
    detail_path.write_text(output, encoding="utf-8")
    timings = parse_timing(output)
    single_level_ms = timings.get("subdivide mesh") if args.subdivision_levels == 1 else None
    level_timings = parse_level_timings(output, single_level_ms)
    mesh_size, subdivided_size, smoothed_size = parse_mesh_sizes(output)
    script_total_ms = (time.perf_counter() - script_begin) * 1000.0
    user_compute_ms = user_compute_wall_ms(executable_wall_ms, timings)
    wall_timings = {
        "script total": script_total_ms,
        "configure": configure_wall_ms,
        "build": build_wall_ms,
        "test executable": executable_wall_ms,
        "user compute": user_compute_ms,
        # The CLI reports the sum of the internal subdivision timings.
        "subdivide entry": timings.get("subdivide mesh"),
        "smooth entry": timings.get("smooth mesh"),
    }
    print_concise_timing(mesh_size, subdivided_size, smoothed_size, timings, wall_timings,
                         level_timings, detail_path, memory_metrics)

    summary = {
        "input": str(input_path),
        "device": "gpu",
        "note": "GPU mode enables existing CUDA kernels and uses CUDA MeshBlock subdivision when subdivision profiling/output is requested.",
        "clusters": args.clusters,
        "target_cells_per_block": args.target_cells_per_block,
        "single_block_max_cells": args.single_block_max_cells,
        "subdivision_levels": args.subdivision_levels,
        "level_timings": level_timings,
        "output_mesh": str(output_mesh) if args.write_source else None,
        "blocks_dir": str(blocks_dir) if args.write_blocks else None,
        "subdivided_mesh": str(subdiv_mesh) if args.write_subdiv and not args.no_subdiv_output else None,
        "smoothed_mesh": str(smooth_mesh) if args.write_smooth else None,
        "mesh_size": mesh_size,
        "subdivided_mesh_size": subdivided_size,
        "smoothed_mesh_size": smoothed_size,
        "timing_ms": timings,
        "wall_timing_ms": wall_timings,
        "memory": memory_metrics,
        "blocks": parse_blocks(output) if args.write_blocks else [],
        "log": str(log_path),
        "detail": str(detail_path),
        "build_log": str(build_log_path) if not args.skip_build else None,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
