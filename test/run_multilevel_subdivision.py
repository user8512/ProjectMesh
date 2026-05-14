import argparse
import json
import time
from pathlib import Path

from run_full_pipeline import (
    clean_path,
    configure_command,
    empty_memory_metrics,
    executable_path,
    parse_blocks,
    parse_mesh_sizes,
    parse_timing,
    print_memory_summary,
    timed_run_command,
    timed_run_command_with_memory,
    user_compute_wall_ms,
)


def parse_level_timings(output):
    levels = []
    for line in output.splitlines():
        stripped = line.strip()
        if not stripped.startswith("subdivision level ") or " ms" not in stripped:
            continue
        prefix, value = stripped.split(":", 1)
        parts = prefix.split()
        try:
            level = int(parts[-1])
            ms = float(value.strip().split()[0])
        except (ValueError, IndexError):
            continue
        levels.append({"level": level, "user_compute_wall_ms": ms})
    return levels


def print_multilevel_summary(
    mesh_size,
    subdivided_size,
    timings,
    wall_timings,
    level_timings,
    detail_path,
    memory_metrics=None,
):
    if mesh_size:
        print("Origin Mesh")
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
    value = timings.get("read mesh")
    if value is not None:
        print(f"  read mesh: {value} ms")
    value = timings.get("write blocks")
    if value is not None:
        print(f"  write blocks: {value} ms")
    value = timings.get("subdivide mesh")
    if value is not None:
        print(f"  subdivide mesh: {value} ms")
    user_compute = wall_timings.get("user compute")
    if user_compute is not None:
        print(f"  user compute wall: {user_compute:.3f} ms")

    for item in level_timings:
        print(f"Timing{item['level']}")
        print(f"  user compute wall: {item['user_compute_wall_ms']:.3f} ms")
    print_memory_summary(memory_metrics)
    print(f"[detail] {detail_path}")


def main():
    script_begin = time.perf_counter()
    parser = argparse.ArgumentParser(description="Run multiple consecutive CC subdivision levels.")
    parser.add_argument("mesh", help="Input .mesh path, e.g. input/cow.mesh")
    parser.add_argument(
        "--subdivision-levels",
        type=int,
        default=2,
        help="Number of consecutive CC subdivision levels.",
    )
    parser.add_argument("-k", "--clusters", default="auto", help="Number of clustering blocks or 'auto'.")
    parser.add_argument("--target-cells-per-block", type=int, default=200000)
    parser.add_argument("--single-block-max-cells", type=int, default=2000000)
    parser.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--write-subdiv", action="store_true", help="Write final after_subdiv.mesh.")
    parser.add_argument("--write-source", action="store_true", help="Write source.mesh.")
    parser.add_argument("--write-blocks", action="store_true", help="Write clustered input blocks under output/blocks.")
    parser.add_argument("--build-dir", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--config", default="Release")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--keep-output", action="store_true")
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

    if args.subdivision_levels < 1:
        raise SystemExit("--subdivision-levels must be >= 1")

    root = Path(__file__).resolve().parents[1]
    input_path = Path(args.mesh)
    input_stem = input_path.stem
    output_root = Path(args.output_root) if args.output_root is not None else root / "output" / f"{input_stem}_levels_{args.subdivision_levels}"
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
        paths = [output_mesh, subdiv_mesh, log_path, detail_path, build_log_path, summary_path]
        if args.write_blocks:
            paths.append(blocks_dir)
        for path in paths:
            clean_path(path)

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
        "--profile-subdivide",
        "--no-subdivide-output",
        "--subdivide-output",
        str(subdiv_mesh),
        "--subdivide-device",
        args.device,
        "--subdivision-levels",
        str(args.subdivision_levels),
    ]
    if args.write_source:
        cmd += ["--write-source"]
    if args.write_blocks:
        cmd += ["--write-blocks"]
    if args.write_subdiv:
        cmd += ["--subdivide"]
        cmd.remove("--no-subdivide-output")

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
    level_timings = parse_level_timings(output)
    if not level_timings and timings.get("total measured") is not None:
        level_timings = [{"level": 1, "user_compute_wall_ms": timings["total measured"]}]

    mesh_size, subdivided_size = parse_mesh_sizes(output)
    script_total_ms = (time.perf_counter() - script_begin) * 1000.0
    wall_timings = {
        "script total": script_total_ms,
        "configure": configure_wall_ms,
        "build": build_wall_ms,
        "test executable": executable_wall_ms,
        "user compute": user_compute_wall_ms(executable_wall_ms, timings),
        "subdivide entry": timings.get("subdivide mesh"),
    }
    print_multilevel_summary(
        mesh_size,
        subdivided_size,
        timings,
        wall_timings,
        level_timings,
        detail_path,
        memory_metrics,
    )

    summary = {
        "input": str(input_path),
        "device": args.device,
        "clusters": args.clusters,
        "target_cells_per_block": args.target_cells_per_block,
        "single_block_max_cells": args.single_block_max_cells,
        "subdivision_levels": args.subdivision_levels,
        "output_mesh": str(output_mesh) if args.write_source else None,
        "blocks_dir": str(blocks_dir) if args.write_blocks else None,
        "subdivided_mesh": str(subdiv_mesh) if args.write_subdiv else None,
        "mesh_size": mesh_size,
        "subdivided_mesh_size": subdivided_size,
        "timing_ms": timings,
        "wall_timing_ms": wall_timings,
        "memory": memory_metrics,
        "level_timings": level_timings,
        "blocks": parse_blocks(output),
        "log": str(log_path),
        "detail": str(detail_path),
        "build_log": str(build_log_path) if not args.skip_build else None,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
