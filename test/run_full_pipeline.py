import argparse
import json
import shutil
import subprocess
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
    for key in ("write subdivided mesh", "write source mesh"):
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
        elif stripped.startswith("source cells:"):
            mesh_size["cells"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("subdivided vertices:"):
            subdivided_size["vertices"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("subdivided cells:"):
            subdivided_size["cells"] = int(stripped.split(":", 1)[1].strip())
    return mesh_size, subdivided_size


def print_concise_timing(mesh_size, subdivided_size, timings, wall_timings, detail_path):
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
    print("Timing")
    for key in ("read mesh", "clustering", "subdivide mesh"):
        value = timings.get(key)
        if value is not None:
            print(f"  {key}: {value} ms")
    user_compute = wall_timings.get("user compute")
    if user_compute is not None:
        print(f"  user compute wall: {user_compute:.3f} ms")
    print("Wall Timing")
    for key in ("script total", "configure", "build", "test executable", "subdivide entry"):
        value = wall_timings.get(key)
        if value is not None:
            print(f"  {key}: {value:.3f} ms")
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
        "--no-subdiv-output",
        action="store_true",
        help="Run subdivision timing but skip writing after_subdiv.mesh.",
    )
    parser.add_argument("--build-dir", default=None, help="Override CMake build directory.")
    parser.add_argument(
        "--output-root",
        default=None,
        help="Override output directory. Defaults to output/<input_stem>.",
    )
    parser.add_argument("--config", default="Release", help="CMake config for multi-config generators.")
    parser.add_argument("--skip-build", action="store_true", help="Skip CMake configure/build.")
    parser.add_argument("--keep-output", action="store_true", help="Do not remove previous output files first.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    input_path = Path(args.mesh)
    input_stem = input_path.stem
    output_root = Path(args.output_root) if args.output_root is not None else root / "output" / input_stem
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
    ]
    if args.write_source:
        cmd += ["--write-source"]
    run_subdivision = not args.no_profile_subdiv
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

    output, executable_wall_ms = timed_run_command(
        cmd,
        cwd=root,
        capture=True,
        echo=False,
        print_captured=False,
    )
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
    print_concise_timing(mesh_size, subdivided_size, timings, wall_timings, detail_path)

    summary = {
        "input": str(input_path),
        "device": args.device,
        "note": "GPU mode enables existing CUDA kernels and uses CUDA MeshBlock subdivision when subdivision profiling/output is requested.",
        "clusters": args.clusters,
        "target_cells_per_block": args.target_cells_per_block,
        "single_block_max_cells": args.single_block_max_cells,
        "output_mesh": str(output_mesh) if args.write_source else None,
        "blocks_dir": str(blocks_dir),
        "subdivided_mesh": str(subdiv_mesh) if args.write_subdiv and not args.no_subdiv_output else None,
        "mesh_size": mesh_size,
        "subdivided_mesh_size": subdivided_size,
        "timing_ms": timings,
        "wall_timing_ms": wall_timings,
        "blocks": parse_blocks(output),
        "log": str(log_path),
        "detail": str(detail_path),
        "build_log": str(build_log_path) if not args.skip_build else None,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
