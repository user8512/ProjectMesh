import argparse
import ctypes
import json
import os
import platform
import shutil
import subprocess
import threading
import time
from pathlib import Path


def run_command(cmd, cwd, capture=False, echo=True, print_captured=True, env=None):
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
            env=env,
        )
        if print_captured:
            print(result.stdout, end="")
        return result.stdout

    subprocess.run(cmd, cwd=cwd, check=True, env=env)
    return ""


def timed_run_command(cmd, cwd, capture=False, echo=True, print_captured=True, env=None):
    begin = time.perf_counter()
    output = run_command(
        cmd,
        cwd=cwd,
        capture=capture,
        echo=echo,
        print_captured=print_captured,
        env=env,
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
    env=None,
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
        env=env,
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
    output, _ = process.communicate()
    elapsed_ms = (time.perf_counter() - begin) * 1000.0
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


def configure_command(root, build_dir, device):
    cmd = ["cmake", "-S", ".", "-B", str(build_dir)]
    if device == "gpu":
        cmd += [
            "-DPROJECTMESH_ENABLE_CUDA=ON",
            "-DCUDAToolkit_ROOT=D:/CUDA",
            "-DCMAKE_CUDA_ARCHITECTURES=86",
        ]
        if (Path("D:/CUDA")).exists():
            cmd += ["-T", "cuda=D:\\CUDA"]
    else:
        cmd += ["-DPROJECTMESH_ENABLE_CUDA=OFF"]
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
    for key in ("write subdivided mesh", "write source mesh", "write blocks"):
        value = timings.get(key)
        if value is not None:
            excluded += value
    # The C++ executable now skips source mesh output by default. If optional
    # output is enabled, subtract only the measured output phases.
    return max(0.0, executable_wall_ms - excluded)


def parse_mesh_sizes(output):
    mesh_size = {}
    subdivided_size = {}
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith("source vertices:"):
            mesh_size["vertices"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("source edges:"):
            mesh_size["edges"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("source faces:"):
            mesh_size["faces"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("source cells:"):
            mesh_size["cells"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("subdivided vertices:"):
            subdivided_size["vertices"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("subdivided cells:"):
            subdivided_size["cells"] = int(stripped.split(":", 1)[1].strip())
    return mesh_size, subdivided_size


def single_level_user_timing_ms(timings):
    return timings.get("total measured") or timings.get("subdivide mesh")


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


def print_concise_timing(mesh_size, subdivided_size, timings, wall_timings, detail_path, memory_metrics=None):
    if mesh_size:
        print("Mesh")
        if "vertices" in mesh_size:
            print(f"  vertices: {mesh_size['vertices']}")
        if "edges" in mesh_size:
            print(f"  edges: {mesh_size['edges']}")
        if "faces" in mesh_size:
            print(f"  faces: {mesh_size['faces']}")
        if "cells" in mesh_size:
            print(f"  cells: {mesh_size['cells']}")
    if subdivided_size:
        print("Subdivided Mesh")
        if "vertices" in subdivided_size:
            print(f"  vertices: {subdivided_size['vertices']}")
        if "cells" in subdivided_size:
            print(f"  cells: {subdivided_size['cells']}")
    print("Timing")
    for key in ("read mesh", "clustering", "cluster only", "subdivide mesh"):
        value = timings.get(key)
        if value is not None:
            print(f"  {key}: {value} ms")
    user_compute = wall_timings.get("user compute")
    if user_compute is not None:
        print(f"  user compute wall: {user_compute:.3f} ms")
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
        description="Run mesh read, clustering, TCSR/TCSC build, and optional CC subdivision."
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
        "--clustering-method",
        choices=["aabb", "kmeans", "metis", "graph"],
        default="aabb",
        help="Initial clustering strategy. 'metis' uses the built-in METIS-like dual-graph partitioner.",
    )
    parser.add_argument(
        "--kmeans-iterations",
        type=int,
        default=10,
        help="Number of Lloyd iterations used by --clustering-method=kmeans.",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "gpu"],
        default="gpu",
        help="Build/run backend. Defaults to gpu; use --device cpu for the CPU path.",
    )
    parser.add_argument(
        "--write-subdiv",
        action="store_true",
        help="Write the subdivided global mesh under output/.",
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
        help="Override output directory. Defaults to output/<input_stem> or output/<input_stem>_<k>blocks for explicit -k.",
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
    parser.add_argument(
        "--cuda-graph-subdiv",
        action="store_true",
        help="Enable the experimental CUDA Graph path for subdivision kernel launch testing.",
    )
    parser.add_argument(
        "--shared-memory-subdiv",
        action="store_true",
        help="Enable the experimental shared-memory point stage for blocks that fit in shared memory.",
    )
    parser.add_argument(
        "--compressed-shared-memory-subdiv",
        action="store_true",
        help="Enable the RxMesh-style compressed shared-memory point stage when blocks fit.",
    )
    parser.add_argument(
        "--strict-compressed-shared-memory-subdiv",
        action="store_true",
        help="Fail if any block cannot use the compressed shared-memory point stage.",
    )
    parser.add_argument(
        "--shared-memory-bytes",
        type=int,
        default=None,
        help="Optional shared-memory byte budget passed to PROJECTMESH_SHARED_MEMORY_BYTES.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    input_path = Path(args.mesh)
    input_stem = input_path.stem
    output_stem = input_stem
    if args.output_root is None:
        try:
            explicit_clusters = int(args.clusters)
        except ValueError:
            explicit_clusters = 0
        if explicit_clusters > 0:
            output_stem = f"{input_stem}_{explicit_clusters}blocks"
    output_root = Path(args.output_root) if args.output_root is not None else root / "output" / output_stem
    if not output_root.is_absolute():
        output_root = root / output_root
    blocks_dir = output_root / "blocks"
    output_mesh = output_root / "source.mesh"
    subdiv_mesh = output_root / "after_subdiv.mesh"
    log_path = output_root / "pipeline.log"
    detail_path = output_root / "timing_detail.txt"
    build_log_path = output_root / "build.log"
    summary_path = output_root / "summary.json"

    build_dir = root / (args.build_dir or ("build_cuda" if args.device == "gpu" else "build_cpu"))

    output_root.mkdir(parents=True, exist_ok=True)
    if not args.keep_output:
        clean_path(output_mesh)
        if args.write_blocks:
            clean_path(blocks_dir)
        clean_path(subdiv_mesh)
        clean_path(log_path)
        clean_path(detail_path)
        clean_path(build_log_path)
        clean_path(summary_path)

    if not args.skip_build:
        configure_output, configure_wall_ms = timed_run_command(
            configure_command(root, build_dir, args.device),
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
        "--clustering-method",
        args.clustering_method,
        "--kmeans-iterations",
        str(args.kmeans_iterations),
    ]
    if args.write_source:
        cmd += ["--write-source"]
    if args.write_blocks:
        cmd += ["--write-blocks"]
    if args.cluster_only:
        cmd += ["--cluster-only"]
    run_subdivision = not args.no_profile_subdiv and not args.cluster_only
    if args.write_subdiv or run_subdivision:
        if run_subdivision:
            cmd += ["--profile-subdivide"]
        if args.no_subdiv_output:
            cmd += ["--no-subdivide-output"]
        if args.write_subdiv:
            cmd += ["--subdivide"]
        cmd += [
            "--subdivide-output",
            str(subdiv_mesh),
            "--subdivide-device",
            args.device,
        ]

    command_env = os.environ.copy()
    if args.cuda_graph_subdiv:
        command_env["PROJECTMESH_CUDA_GRAPH_SUBDIV"] = "1"
    if args.shared_memory_subdiv:
        command_env["PROJECTMESH_SHARED_MEMORY_SUBDIV"] = "1"
    if args.compressed_shared_memory_subdiv:
        command_env["PROJECTMESH_COMPRESSED_SHARED_MEMORY_SUBDIV"] = "1"
    if args.strict_compressed_shared_memory_subdiv:
        command_env["PROJECTMESH_COMPRESSED_SHARED_MEMORY_SUBDIV"] = "1"
        command_env["PROJECTMESH_STRICT_COMPRESSED_SHARED_MEMORY_SUBDIV"] = "1"
    if args.shared_memory_bytes is not None:
        command_env["PROJECTMESH_SHARED_MEMORY_BYTES"] = str(args.shared_memory_bytes)

    if args.profile_memory:
        output, executable_wall_ms, memory_metrics = timed_run_command_with_memory(
            cmd,
            cwd=root,
            capture=True,
            echo=False,
            print_captured=False,
            sample_interval_s=args.memory_sample_interval,
            env=command_env,
        )
    else:
        output, executable_wall_ms = timed_run_command(
            cmd,
            cwd=root,
            capture=True,
            echo=False,
            print_captured=False,
            env=command_env,
        )
        memory_metrics = empty_memory_metrics(False, args.memory_sample_interval)
    log_path.write_text(output, encoding="utf-8")
    detail_path.write_text(output, encoding="utf-8")
    timings = parse_timing(output)
    mesh_size, subdivided_size = parse_mesh_sizes(output)
    script_total_ms = (time.perf_counter() - script_begin) * 1000.0
    user_compute_ms = user_compute_wall_ms(executable_wall_ms, timings)
    wall_timings = {
        "script total": script_total_ms,
        "configure": configure_wall_ms,
        "build": build_wall_ms,
        "test executable": executable_wall_ms,
        "user compute": user_compute_ms,
        # C++ measures this around Mesh::catmullClarkSubdivide*() itself,
        # i.e. from entering the subdivision entrypoint to returning the mesh.
        "subdivide entry": timings.get("subdivide mesh"),
    }
    print_concise_timing(mesh_size, subdivided_size, timings, wall_timings, detail_path, memory_metrics)

    summary = {
        "input": str(input_path),
        "device": args.device,
        "note": "GPU mode enables existing CUDA kernels and uses CUDA MeshBlock subdivision when subdivision profiling/output is requested.",
        "cuda_graph_subdiv": args.cuda_graph_subdiv,
        "shared_memory_subdiv": args.shared_memory_subdiv,
        "compressed_shared_memory_subdiv": args.compressed_shared_memory_subdiv,
        "strict_compressed_shared_memory_subdiv": args.strict_compressed_shared_memory_subdiv,
        "shared_memory_bytes": args.shared_memory_bytes,
        "clusters": args.clusters,
        "clustering_method": args.clustering_method,
        "kmeans_iterations": args.kmeans_iterations,
        "target_cells_per_block": args.target_cells_per_block,
        "single_block_max_cells": args.single_block_max_cells,
        "output_mesh": str(output_mesh) if args.write_source else None,
        "blocks_dir": str(blocks_dir) if args.write_blocks else None,
        "subdivided_mesh": str(subdiv_mesh) if args.write_subdiv and not args.no_subdiv_output else None,
        "mesh_size": mesh_size,
        "subdivided_mesh_size": subdivided_size,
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
