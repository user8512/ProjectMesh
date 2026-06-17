import argparse
import json
import time
from pathlib import Path

from run_full_pipeline import (
    clean_path,
    configure_command,
    empty_memory_metrics,
    executable_path,
    print_memory_summary,
    timed_run_command,
    timed_run_command_with_memory,
    user_compute_wall_ms,
)


def resolve_mesh_path(root, mesh_arg):
    path = Path(mesh_arg)
    if path.exists():
        return path

    if not path.is_absolute() and path.parent == Path("."):
        input_path = root / "input" / path
        if input_path.exists():
            return input_path

    if not path.is_absolute():
        project_path = root / path
        if project_path.exists():
            return project_path

    raise SystemExit(f"Input mesh not found: {mesh_arg}")


def parse_smoothing_output(output):
    data = {}
    for line in output.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("source vertices:"):
            data["source_vertices"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("source cells:"):
            data["source_cells"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("smoothed vertices:"):
            data["smoothed_vertices"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("smoothed cells:"):
            data["smoothed_cells"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("read mesh:") and " ms" in stripped:
            data["read_mesh_ms"] = float(stripped.split(":", 1)[1].strip().split()[0])
        elif stripped.startswith("smooth mesh:") and " ms" in stripped:
            data["smooth_mesh_ms"] = float(stripped.split(":", 1)[1].strip().split()[0])
        elif stripped.startswith("iterations:"):
            data["iterations"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("processed blocks:"):
            data["processed_blocks"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("build boundary:") and " ms" in stripped:
            data["build_boundary_ms"] = float(stripped.split(":", 1)[1].strip().split()[0])
        elif stripped.startswith("build block structures:") and " ms" in stripped:
            data["build_blocks_ms"] = float(stripped.split(":", 1)[1].strip().split()[0])
        elif stripped.startswith("smooth vertices:") and " ms" in stripped:
            data["smooth_vertices_ms"] = float(stripped.split(":", 1)[1].strip().split()[0])
        elif stripped.startswith("merge blocks:") and " ms" in stripped:
            data["merge_blocks_ms"] = float(stripped.split(":", 1)[1].strip().split()[0])
        elif stripped.startswith("total measured:") and " ms" in stripped:
            data["total_measured_ms"] = float(stripped.split(":", 1)[1].strip().split()[0])
    return data


def average_case(case_runs):
    if not case_runs:
        return {}

    numeric_keys = set()
    for run in case_runs:
        for key, value in run["timing"].items():
            if isinstance(value, (int, float)):
                numeric_keys.add(key)

    averaged = {}
    for key in sorted(numeric_keys):
        averaged[key] = sum(run["timing"].get(key, 0.0) for run in case_runs) / len(case_runs)

    wall_keys = set()
    for run in case_runs:
        for key, value in run["wall_timing_ms"].items():
            if isinstance(value, (int, float)):
                wall_keys.add(key)
    averaged_wall = {}
    for key in sorted(wall_keys):
        values = [
            run["wall_timing_ms"][key]
            for run in case_runs
            if isinstance(run["wall_timing_ms"].get(key), (int, float))
        ]
        if values:
            averaged_wall[key] = sum(values) / len(values)

    return {
        "timing": averaged,
        "wall_timing_ms": averaged_wall,
    }


def run_case(
    exe,
    root,
    mesh_path,
    output_dir,
    case_name,
    clusters,
    single_block_max_cells,
    target_cells_per_block,
    device,
    iterations,
    smoothing_lambda,
    move_boundary,
    write_mesh,
    profile_memory,
    memory_sample_interval,
):
    case_dir = output_dir / case_name
    case_dir.mkdir(parents=True, exist_ok=True)
    source_mesh = case_dir / "source.mesh"
    blocks_dir = case_dir / "blocks"
    smooth_mesh = case_dir / "after_smooth.mesh"
    log_path = case_dir / "smoothing.log"

    for path in (source_mesh, blocks_dir, smooth_mesh, log_path):
        clean_path(path)

    cmd = [
        str(exe),
        str(mesh_path),
        str(source_mesh),
        str(blocks_dir),
        str(clusters),
        "--target-cells-per-block",
        str(target_cells_per_block),
        "--single-block-max-cells",
        str(single_block_max_cells),
        "--profile-smooth",
        "--smooth-device",
        device,
        "--smooth-iterations",
        str(iterations),
        "--smooth-lambda",
        str(smoothing_lambda),
        "--smooth-output",
        str(smooth_mesh),
    ]
    if write_mesh:
        cmd += ["--smooth"]
    else:
        cmd += ["--no-smooth-output"]
    if move_boundary:
        cmd += ["--smooth-move-boundary"]

    if profile_memory:
        output, executable_wall_ms, memory_metrics = timed_run_command_with_memory(
            cmd,
            cwd=root,
            capture=True,
            echo=False,
            print_captured=False,
            sample_interval_s=memory_sample_interval,
        )
    else:
        output, executable_wall_ms = timed_run_command(
            cmd,
            cwd=root,
            capture=True,
            echo=False,
            print_captured=False,
        )
        memory_metrics = empty_memory_metrics(False, memory_sample_interval)

    log_path.write_text(output, encoding="utf-8")
    timing = parse_smoothing_output(output)
    wall_timing = {
        "test_executable": executable_wall_ms,
        "user_compute": user_compute_wall_ms(executable_wall_ms, timing),
        "smooth_entry": timing.get("smooth_mesh_ms"),
    }
    return {
        "case": case_name,
        "clusters": str(clusters),
        "single_block_max_cells": single_block_max_cells,
        "target_cells_per_block": target_cells_per_block,
        "command": [str(item) for item in cmd],
        "timing": timing,
        "wall_timing_ms": wall_timing,
        "memory": memory_metrics,
        "log": str(log_path),
        "smoothed_mesh": str(smooth_mesh) if write_mesh else None,
    }


def print_case_summary(case):
    timing = case["timing"]
    wall = case["wall_timing_ms"]
    print(case["case"])
    print(f"  clusters: {case['clusters']}")
    if "processed_blocks" in timing:
        print(f"  processed blocks: {timing['processed_blocks']}")
    for key, label in (
        ("build_boundary_ms", "build boundary"),
        ("build_blocks_ms", "build blocks"),
        ("smooth_vertices_ms", "smooth vertices"),
        ("merge_blocks_ms", "merge blocks"),
        ("smooth_mesh_ms", "smooth total"),
    ):
        value = timing.get(key)
        if value is not None:
            print(f"  {label}: {value:.3f} ms")
    user_compute = wall.get("user_compute")
    if user_compute is not None:
        print(f"  user compute wall: {user_compute:.3f} ms")
    print(f"  detail: {case['log']}")


def main():
    script_begin = time.perf_counter()
    parser = argparse.ArgumentParser(
        description="Compare Laplacian smoothing timing for single-block and blocked paths."
    )
    parser.add_argument("mesh", help="Input .mesh file. Bare names resolve under input/.")
    parser.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument(
        "--blocked-clusters",
        default="32",
        help="Cluster count for blocked smoothing. Use auto for adaptive mode.",
    )
    parser.add_argument(
        "--target-cells-per-block",
        type=int,
        default=200000,
        help="Adaptive target core cells per block.",
    )
    parser.add_argument(
        "--blocked-single-block-max-cells",
        type=int,
        default=0,
        help="Single-block threshold for the blocked case. Default 0 forces blocking.",
    )
    parser.add_argument("--smooth-iterations", type=int, default=1)
    parser.add_argument("--smooth-lambda", type=float, default=0.5)
    parser.add_argument("--smooth-move-boundary", action="store_true")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--write-smooth", action="store_true", help="Write after_smooth.mesh for each case.")
    parser.add_argument("--build-dir", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--config", default="Release")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--profile-memory", action="store_true")
    parser.add_argument("--memory-sample-interval", type=float, default=0.5)
    args = parser.parse_args()

    if args.repeat < 1:
        raise SystemExit("--repeat must be >= 1")
    if args.smooth_iterations < 1:
        raise SystemExit("--smooth-iterations must be >= 1")

    root = Path(__file__).resolve().parents[1]
    mesh_path = resolve_mesh_path(root, args.mesh)
    build_dir = root / (args.build_dir or ("build_cuda" if args.device == "gpu" else "build_cpu"))
    output_root = (
        Path(args.output_root)
        if args.output_root
        else root / "output" / f"{mesh_path.stem}_smooth_compare"
    )
    if not output_root.is_absolute():
        output_root = root / output_root
    output_root.mkdir(parents=True, exist_ok=True)

    build_log_path = output_root / "build.log"
    summary_path = output_root / "summary.json"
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
            ["cmake", "--build", str(build_dir), "--config", args.config, "--target", "meshblock_test"],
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

    runs = []
    for run_index in range(args.repeat):
        run_suffix = f"run_{run_index + 1:02d}"
        single = run_case(
            exe=exe,
            root=root,
            mesh_path=mesh_path,
            output_dir=output_root,
            case_name=f"single_block_{run_suffix}",
            clusters="1",
            single_block_max_cells=0,
            target_cells_per_block=args.target_cells_per_block,
            device=args.device,
            iterations=args.smooth_iterations,
            smoothing_lambda=args.smooth_lambda,
            move_boundary=args.smooth_move_boundary,
            write_mesh=args.write_smooth,
            profile_memory=args.profile_memory,
            memory_sample_interval=args.memory_sample_interval,
        )
        blocked = run_case(
            exe=exe,
            root=root,
            mesh_path=mesh_path,
            output_dir=output_root,
            case_name=f"blocked_{run_suffix}",
            clusters=args.blocked_clusters,
            single_block_max_cells=args.blocked_single_block_max_cells,
            target_cells_per_block=args.target_cells_per_block,
            device=args.device,
            iterations=args.smooth_iterations,
            smoothing_lambda=args.smooth_lambda,
            move_boundary=args.smooth_move_boundary,
            write_mesh=args.write_smooth,
            profile_memory=args.profile_memory,
            memory_sample_interval=args.memory_sample_interval,
        )
        runs.append({"run": run_index + 1, "single_block": single, "blocked": blocked})

    averages = {
        "single_block": average_case([run["single_block"] for run in runs]),
        "blocked": average_case([run["blocked"] for run in runs]),
    }

    first = runs[0]
    mesh_info = first["single_block"]["timing"]
    print("Mesh")
    print(f"  vertices: {mesh_info.get('source_vertices', 0)}")
    print(f"  cells: {mesh_info.get('source_cells', 0)}")
    print("Settings")
    print(f"  device: {args.device}")
    print(f"  iterations: {args.smooth_iterations}")
    print(f"  lambda: {args.smooth_lambda}")
    print(f"  repeat: {args.repeat}")
    print("Timing")
    print_case_summary(first["single_block"])
    print_case_summary(first["blocked"])
    if args.repeat > 1:
        print("Average")
        for name in ("single_block", "blocked"):
            timing = averages[name]["timing"]
            print(name)
            for key in ("build_blocks_ms", "smooth_vertices_ms", "merge_blocks_ms", "smooth_mesh_ms"):
                if key in timing:
                    print(f"  {key}: {timing[key]:.3f} ms")
    if args.profile_memory:
        print("Memory")
        print("single_block")
        print_memory_summary(first["single_block"]["memory"])
        print("blocked")
        print_memory_summary(first["blocked"]["memory"])

    summary = {
        "input": str(mesh_path),
        "device": args.device,
        "smooth_iterations": args.smooth_iterations,
        "smooth_lambda": args.smooth_lambda,
        "smooth_move_boundary": args.smooth_move_boundary,
        "blocked_clusters": args.blocked_clusters,
        "target_cells_per_block": args.target_cells_per_block,
        "blocked_single_block_max_cells": args.blocked_single_block_max_cells,
        "repeat": args.repeat,
        "script_total_ms": (time.perf_counter() - script_begin) * 1000.0,
        "configure_ms": configure_wall_ms,
        "build_ms": build_wall_ms,
        "runs": runs,
        "averages": averages,
        "build_log": str(build_log_path) if not args.skip_build else None,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[summary] {summary_path}")


if __name__ == "__main__":
    main()
