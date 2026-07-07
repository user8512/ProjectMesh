import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from run_full_pipeline import clean_path, configure_command, executable_path, timed_run_command


METHODS = ("single-block", "kmeans-basic", "topology-aware", "topology-repair")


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


def run_captured(cmd, cwd, env):
    begin = time.perf_counter()
    result = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    return result.stdout, (time.perf_counter() - begin) * 1000.0


def parse_meshblock_output(output, operation):
    data = {}
    section = None
    for line in output.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped == "subdivide detail":
            section = "subdivide"
            continue
        if stripped == "smooth detail":
            section = "smooth"
            continue

        if stripped.startswith("source vertices:"):
            data["source_vertices"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("source cells:"):
            data["source_cells"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("subdivided vertices:"):
            data["output_vertices"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("subdivided cells:"):
            data["output_cells"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("smoothed vertices:"):
            data["output_vertices"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("smoothed cells:"):
            data["output_cells"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("processed blocks:"):
            data["processed_blocks"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("pipeline depth:"):
            data["pipeline_depth"] = int(stripped.split(":", 1)[1].strip())
        elif ":" in stripped and " ms" in stripped:
            key, value = stripped.split(":", 1)
            try:
                ms = float(value.strip().split()[0])
            except ValueError:
                continue
            normalized = key.strip().replace(" ", "_").replace("/", "_").replace("-", "_") + "_ms"
            if section in ("subdivide", "smooth"):
                data[f"{section}_{normalized}"] = ms
            data[normalized] = ms

    if operation == "subdivide":
        data["full_operation_ms"] = (
            data.get("subdivide_total_measured_ms")
            or data.get("total_measured_ms")
            or data.get("subdivide_mesh_ms")
        )
        data["representative_ms"] = (
            data.get("subdivide_after_block_build_ms")
            or data.get("after_block_build_ms")
            or data["full_operation_ms"]
        )
        data["representative_metric"] = "after_block_build"
        data["block_build_metric_ms"] = data.get("build_block_structures_ms")
        data["block_build_metric_name"] = "build_block_structures"
    elif operation == "smooth":
        data["full_operation_ms"] = (
            data.get("smooth_total_measured_ms")
            or data.get("total_measured_ms")
            or data.get("smooth_mesh_ms")
        )
        data["representative_ms"] = (
            data.get("smooth_after_block_build_ms")
            or data.get("after_block_build_ms")
            or data.get("smooth_smooth_vertices_ms")
            or data.get("smooth_vertices_ms")
            or data["full_operation_ms"]
        )
        data["representative_metric"] = "after_block_build"
        raw_build = data.get("build_block_structures_ms")
        if raw_build is not None:
            data["block_build_metric_ms"] = raw_build
            data["block_build_metric_name"] = "build_block_structures"
    return data


def method_env(method, args):
    env = os.environ.copy()
    env["PROJECTMESH_TRACE_CLUSTERING"] = "1"
    env["PROJECTMESH_KMEANS_ITERATIONS"] = str(args.kmeans_iterations)
    env["PROJECTMESH_KMEANS_CONVERGENCE_EPSILON"] = str(args.kmeans_convergence_epsilon)
    if method == "single-block":
        env["PROJECTMESH_DISABLE_SINGLE_BLOCK_FAST_PATH"] = "0"
    else:
        env["PROJECTMESH_PARTITION_METHOD"] = method
    return env


def method_cluster_arg(method, args):
    if method == "single-block":
        return "1"
    return args.clusters


def base_command(exe, mesh_path, case_dir, clusters, args):
    return [
        str(exe),
        str(mesh_path),
        str(case_dir / "source.mesh"),
        str(case_dir / "blocks"),
        str(clusters),
        "--target-cells-per-block",
        str(args.target_cells_per_block),
        "--single-block-max-cells",
        str(args.single_block_max_cells),
    ]


def run_operation(exe, root, mesh_path, output_root, method, operation, run_index, args):
    case_dir = output_root / method / f"{operation}_run_{run_index:02d}"
    clean_path(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)

    clusters = method_cluster_arg(method, args)
    cmd = base_command(exe, mesh_path, case_dir, clusters, args)
    if operation == "subdivide":
        cmd += [
            "--profile-subdivide",
            "--subdivide-device",
            args.device,
            "--subdivision-levels",
            str(args.subdivision_levels),
            "--no-subdivide-output",
        ]
    elif operation == "smooth":
        cmd += [
            "--profile-smooth",
            "--smooth-device",
            args.device,
            "--smooth-iterations",
            str(args.smooth_iterations),
            "--smooth-lambda",
            str(args.smooth_lambda),
            "--no-smooth-output",
        ]
        if args.smooth_move_boundary:
            cmd += ["--smooth-move-boundary"]
    else:
        raise ValueError(operation)

    output, executable_wall_ms = run_captured(cmd, cwd=root, env=method_env(method, args))
    log_path = case_dir / f"{operation}.log"
    log_path.write_text(output, encoding="utf-8")
    timing = parse_meshblock_output(output, operation)
    return {
        "method": method,
        "operation": operation,
        "run": run_index,
        "clusters": clusters,
        "command": [str(item) for item in cmd],
        "executable_wall_ms": executable_wall_ms,
        "timing": timing,
        "representative_ms": timing.get("representative_ms"),
        "log": str(log_path),
    }


def average_results(results):
    grouped = {}
    for item in results:
        key = (item["method"], item["operation"])
        grouped.setdefault(key, []).append(item)

    def mean(values):
        values = [value for value in values if isinstance(value, (int, float))]
        return sum(values) / len(values) if values else None

    averages = {}
    for key, items in grouped.items():
        averages[f"{key[0]}:{key[1]}"] = {
            "representative_ms": mean(item.get("representative_ms") for item in items),
            "full_operation_ms": mean(item["timing"].get("full_operation_ms") for item in items),
            "partition_ms": mean(item["timing"].get("partition_ms") for item in items),
            "block_build_ms": mean(
                item["timing"].get("block_build_metric_ms") for item in items
            ),
            "smooth_block_sum_ms": mean(
                item["timing"].get("smooth_block_sum_ms") for item in items
            ),
            "runs": len(items),
        }
    return averages


def ratio(numerator, denominator):
    if numerator is None or denominator in (None, 0):
        return None
    return numerator / denominator


def print_table(averages):
    print("Representative metric")
    print("  single-block: clusters=1, no partitioning, forced single-block fast path")
    print("  rep_ms subdivide: after block build")
    print("  rep_ms smooth: after block build")
    print("  smooth_sum_ms: summed per-block smooth work, useful for parallelism/overlap diagnostics")
    print("  block_build_ms: comparable block structure construction time")
    print(
        f"{'operation':>12} {'method':>16} {'rep_ms':>14} "
        f"{'partition_ms':>14} {'block_build_ms':>16} {'smooth_sum_ms':>16} {'full_ms':>14} "
        f"{'ratio_vs_single':>16} {'ratio_vs_basic':>16}"
    )
    for operation in ("subdivide", "smooth"):
        single = averages.get(f"single-block:{operation}", {})
        basic = averages.get(f"kmeans-basic:{operation}", {})
        single_rep = single.get("representative_ms")
        basic_rep = basic.get("representative_ms")
        for method in METHODS:
            values = averages.get(f"{method}:{operation}", {})
            rep = values.get("representative_ms")
            partition = values.get("partition_ms")
            block_build = values.get("block_build_ms")
            smooth_sum = values.get("smooth_block_sum_ms")
            full = values.get("full_operation_ms")
            ratio_to_single = ratio(rep, single_rep)
            ratio_to_basic = ratio(rep, basic_rep)
            rep_text = f"{rep:.3f}" if rep is not None else "n/a"
            partition_text = f"{partition:.3f}" if partition is not None else "n/a"
            block_build_text = f"{block_build:.3f}" if block_build is not None else "n/a"
            smooth_sum_text = f"{smooth_sum:.3f}" if smooth_sum is not None else "n/a"
            full_text = f"{full:.3f}" if full is not None else "n/a"
            single_ratio_text = f"{ratio_to_single:.3f}" if ratio_to_single is not None else "n/a"
            basic_ratio_text = f"{ratio_to_basic:.3f}" if ratio_to_basic is not None else "n/a"
            print(
                f"{operation:>12} {method:>16} {rep_text:>14} "
                f"{partition_text:>14} {block_build_text:>16} {smooth_sum_text:>16} {full_text:>14} "
                f"{single_ratio_text:>16} {basic_ratio_text:>16}"
            )


def main():
    script_begin = time.perf_counter()
    parser = argparse.ArgumentParser(
        description=(
            "Compare CC subdivision and Laplacian smoothing time for no partitioning, "
            "basic KMeans, topology-aware KMeans, and topology-repair partitioning."
        )
    )
    parser.add_argument("mesh", help="Input .mesh path or bare name under input/.")
    parser.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("-k", "--clusters", default="32", help="Block count, or auto.")
    parser.add_argument("--target-cells-per-block", type=int, default=200000)
    parser.add_argument(
        "--single-block-max-cells",
        type=int,
        default=0,
        help="Default 0 forces the requested multi-block path even for small meshes.",
    )
    parser.add_argument("--subdivision-levels", type=int, default=1)
    parser.add_argument("--smooth-iterations", type=int, default=1)
    parser.add_argument("--smooth-lambda", type=float, default=0.5)
    parser.add_argument("--smooth-move-boundary", action="store_true")
    parser.add_argument("--kmeans-iterations", type=int, default=8)
    parser.add_argument("--kmeans-convergence-epsilon", type=float, default=1.0e-4)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--build-dir", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--config", default="Release")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()

    if args.repeat < 1:
        raise SystemExit("--repeat must be >= 1")
    if args.subdivision_levels < 1:
        raise SystemExit("--subdivision-levels must be >= 1")
    if args.smooth_iterations < 1:
        raise SystemExit("--smooth-iterations must be >= 1")

    root = Path(__file__).resolve().parents[1]
    mesh_path = resolve_mesh_path(root, args.mesh)
    build_dir = root / (args.build_dir or ("build_cuda" if args.device == "gpu" else "build_cpu"))
    output_root = (
        Path(args.output_root)
        if args.output_root
        else root / "output" / f"{mesh_path.stem}_partition_compute_compare"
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

    results = []
    for run_index in range(1, args.repeat + 1):
        for method in METHODS:
            for operation in ("subdivide", "smooth"):
                results.append(
                    run_operation(
                        exe=exe,
                        root=root,
                        mesh_path=mesh_path,
                        output_root=output_root,
                        method=method,
                        operation=operation,
                        run_index=run_index,
                        args=args,
                    )
                )

    averages = average_results(results)
    first_timing = results[0]["timing"] if results else {}

    print("Mesh")
    print(f"  path: {mesh_path}")
    if "source_vertices" in first_timing:
        print(f"  vertices: {first_timing['source_vertices']}")
    if "source_cells" in first_timing:
        print(f"  cells: {first_timing['source_cells']}")
    print("Settings")
    print(f"  device: {args.device}")
    print(f"  clusters: {args.clusters}")
    print("  single-block baseline: clusters=1")
    print(f"  repeat: {args.repeat}")
    print_table(averages)
    print(f"[summary] {summary_path}")

    summary = {
        "input": str(mesh_path),
        "device": args.device,
        "methods": list(METHODS),
        "clusters": args.clusters,
        "single_block_baseline_clusters": "1",
        "target_cells_per_block": args.target_cells_per_block,
        "single_block_max_cells": args.single_block_max_cells,
        "subdivision_levels": args.subdivision_levels,
        "smooth_iterations": args.smooth_iterations,
        "smooth_lambda": args.smooth_lambda,
        "smooth_move_boundary": args.smooth_move_boundary,
        "kmeans_iterations": args.kmeans_iterations,
        "kmeans_convergence_epsilon": args.kmeans_convergence_epsilon,
        "repeat": args.repeat,
        "representative_metric": (
            "rep_ms keeps the prior representative proxy: subdivide uses after block build, "
            "smooth also uses after block build. smooth_vertices_ms and smooth_block_sum_ms are "
            "diagnostic fields; smooth_block_sum_ms records summed per-block "
            "smooth work. full_operation_ms records the printed 'subdivide mesh' "
            "/ 'smooth mesh' operation time, which excludes mesh read and optional output but "
            "includes partitioning, block construction, compute, and merge."
        ),
        "script_total_ms": (time.perf_counter() - script_begin) * 1000.0,
        "configure_ms": configure_wall_ms,
        "build_ms": build_wall_ms,
        "results": results,
        "averages": averages,
        "build_log": str(build_log_path) if not args.skip_build else None,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
