import argparse
import csv
import json
import math
import time
from pathlib import Path

from run_full_pipeline import (
    clean_path,
    configure_command,
    empty_memory_metrics,
    executable_path,
    parse_timing,
    timed_run_command,
    timed_run_command_with_memory,
    user_compute_wall_ms,
)


TIMING_KEYS = {
    "read mesh": "read_mesh_ms",
    "build global ids": "build_global_ids_ms",
    "compute cell centroids": "compute_cell_centroids_ms",
    "AABB clustering": "aabb_clustering_ms",
    "build block structures": "build_block_structures_ms",
    "Pk core lists": "pk_core_lists_ms",
    "Pk vertex-cell adjacency": "pk_vertex_cell_adjacency_ms",
    "Pk raw block packing": "pk_raw_block_packing_ms",
    "Lk input upload": "lk_input_upload_ms",
    "Lk local entities": "lk_local_entities_ms",
    "Lk top-down materialize": "lk_top_down_materialize_ms",
    "Ok TCSC/operators": "ok_tcsc_operators_ms",
    "Lk/Ok connectivity total": "lk_ok_connectivity_total_ms",
    "block total": "block_total_ms",
    "block point compute": "block_point_compute_ms",
    "block child topology": "block_child_topology_ms",
    "block GPU download": "block_gpu_download_ms",
    "block build TCSR/TCSC": "block_build_tcsr_tcsc_ms",
    "block local/global remap": "block_local_global_remap_ms",
    "merge/dedup": "merge_dedup_ms",
    "final raw assembly": "final_raw_assembly_ms",
    "after block build": "after_block_build_ms",
    "total measured": "subdivide_total_measured_ms",
    "subdivide mesh": "subdivide_mesh_ms",
}

SMOOTHING_TIMING_KEYS = {
    "read mesh": "read_mesh_ms",
    "build block structures": "build_block_structures_ms",
    "build boundary": "build_boundary_ms",
    "smooth vertices": "smooth_vertices_ms",
    "merge blocks": "merge_blocks_ms",
    "smooth mesh": "smooth_mesh_ms",
    "optimize mesh": "optimize_mesh_ms",
    "total measured": "smooth_total_measured_ms",
}

ALGORITHM_LABELS = {"subdivision": "Subdivision", "laplacian": "Laplacian smoothing"}
OPERATION_FIELDS = {"subdivision": "subdivide_mesh_ms", "laplacian": "smooth_mesh_ms", "cae": "optimize_mesh_ms"}

CSV_FIELDS = [
    "model",
    "algorithm",
    "case",
    "device",
    "clusters_arg",
    "target_cells_per_block",
    "single_block_max_cells",
    "processed_blocks",
    "pipeline_depth",
    "source_vertices",
    "source_cells",
    "subdivided_vertices",
    "subdivided_cells",
    "read_mesh_ms",
    "build_global_ids_ms",
    "partitioning_ms",
    "compute_cell_centroids_ms",
    "aabb_clustering_ms",
    "build_block_structures_ms",
    "pk_core_lists_ms",
    "pk_vertex_cell_adjacency_ms",
    "pk_raw_block_packing_ms",
    "lk_input_upload_ms",
    "lk_local_entities_ms",
    "lk_top_down_materialize_ms",
    "ok_tcsc_operators_ms",
    "lk_ok_connectivity_total_ms",
    "block_build_tcsr_tcsc_ms",
    "block_point_compute_ms",
    "block_child_topology_ms",
    "block_gpu_download_ms",
    "block_local_global_remap_ms",
    "merge_dedup_ms",
    "final_raw_assembly_ms",
    "assembly_ms",
    "block_total_ms",
    "after_block_build_ms",
    "subdivide_total_measured_ms",
    "subdivide_mesh_ms",
    "iterations",
    "smoothed_vertices",
    "smoothed_cells",
    "build_boundary_ms",
    "smooth_vertices_ms",
    "merge_blocks_ms",
    "smooth_total_measured_ms",
    "smooth_mesh_ms",
    "operation_ms",
    "wall_excluding_read_ms",
    "user_compute_wall_ms",
    "test_executable_wall_ms",
    "peak_cpu_working_set_mb",
    "peak_cpu_private_mb",
    "peak_gpu_memory_mb",
    "gpu_memory_source",
    "wall_ratio_vs_unblocked",
    "subdivide_ratio_vs_unblocked",
    "subdivide_speedup_vs_unblocked",
    "operation_ratio_vs_unblocked",
    "operation_speedup_vs_unblocked",
    "gpu_memory_ratio_vs_unblocked",
    "gpu_memory_reduction_percent_vs_unblocked",
]

SUBDIVISION_TEXT_FIELDS = (
    ("partitioning [wall]", "partitioning_ms"),
    ("Pk core lists [wall]", "pk_core_lists_ms"),
    ("Pk vertex-cell adjacency [wall]", "pk_vertex_cell_adjacency_ms"),
    ("Pk raw block packing [sum]", "pk_raw_block_packing_ms"),
    ("Lk input upload [sum]", "lk_input_upload_ms"),
    ("Lk local entities [sum]", "lk_local_entities_ms"),
    ("Lk top-down materialize [sum]", "lk_top_down_materialize_ms"),
    ("Ok TCSC/operators [sum]", "ok_tcsc_operators_ms"),
    ("Lk/Ok connectivity total [sum]", "lk_ok_connectivity_total_ms"),
    ("block/TCSR build [wall]", "block_build_tcsr_tcsc_ms"),
    ("GPU point compute [span]", "block_point_compute_ms"),
    ("child topology [sum]", "block_child_topology_ms"),
    ("GPU download [sum]", "block_gpu_download_ms"),
    ("CPU local/global remap [max]", "block_local_global_remap_ms"),
    ("assembly [sum]", "assembly_ms"),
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


def parse_breakdown_output(output, algorithm):
    data = {}
    timing_keys = TIMING_KEYS if algorithm == "subdivision" else SMOOTHING_TIMING_KEYS
    count_fields = {
        "source vertices": "source_vertices",
        "source cells": "source_cells",
        "subdivided vertices": "subdivided_vertices",
        "subdivided cells": "subdivided_cells",
        "smoothed vertices": "smoothed_vertices",
        "smoothed cells": "smoothed_cells",
        "optimized vertices": "optimized_vertices",
        "optimized cells": "optimized_cells",
        "processed blocks": "processed_blocks",
        "pipeline depth": "pipeline_depth",
        "iterations": "iterations",
    }
    for line in output.splitlines():
        stripped = line.strip()
        if not stripped or ":" not in stripped:
            continue

        key, value = stripped.split(":", 1)
        key = key.split("[", 1)[0].strip()
        value = value.strip()
        if key in count_fields:
            data[count_fields[key]] = int(value)
        elif key in timing_keys and " ms" in value:
            try:
                data[timing_keys[key]] = float(value.split()[0])
            except ValueError:
                pass

    add_derived_fields(data)
    operation_key = OPERATION_FIELDS[algorithm]
    if operation_key in data:
        data["operation_ms"] = data[operation_key]
    return data


def add_derived_fields(data):
    centroids = data.get("compute_cell_centroids_ms", 0.0)
    clustering = data.get("aabb_clustering_ms", 0.0)
    if "compute_cell_centroids_ms" in data or "aabb_clustering_ms" in data:
        data["partitioning_ms"] = centroids + clustering

    merge = data.get("merge_dedup_ms", 0.0)
    final = data.get("final_raw_assembly_ms", 0.0)
    if "merge_dedup_ms" in data or "final_raw_assembly_ms" in data:
        data["assembly_ms"] = merge + final


def numeric_mean(values):
    values = [value for value in values if isinstance(value, (int, float))]
    return sum(values) / len(values) if values else None


def average_runs(runs):
    if not runs:
        return {}

    averaged = {}
    timing_keys = set()
    for run in runs:
        timing_keys.update(run["timing"].keys())

    for key in sorted(timing_keys):
        mean = numeric_mean([run["timing"].get(key) for run in runs])
        if mean is not None:
            averaged[key] = mean

    wall = {}
    for key in ("test_executable", "user_compute"):
        mean = numeric_mean([run["wall_timing_ms"].get(key) for run in runs])
        if mean is not None:
            wall[key] = mean

    memory = empty_memory_metrics(runs[0]["memory"]["enabled"], runs[0]["memory"]["sample_interval_s"])
    sampled_runs = [run["memory"] for run in runs if run["memory"]["samples"] > 1]
    for key in (
        "peak_cpu_working_set_mb",
        "peak_cpu_private_mb",
        "peak_gpu_total_delta_mb",
    ):
        mean = numeric_mean([sample.get(key) for sample in sampled_runs])
        if mean is not None:
            memory[key] = mean
    gpu_samples = [sample for sample in sampled_runs if sample.get("peak_gpu_used_mb")]
    gpu_sources = {sample.get("gpu_memory_source") for sample in gpu_samples}
    if len(gpu_sources) == 1:
        memory["gpu_memory_source"] = next(iter(gpu_sources))
        memory["peak_gpu_used_mb"] = numeric_mean([sample["peak_gpu_used_mb"] for sample in gpu_samples])
    memory["samples"] = sum(run["memory"].get("samples", 0) for run in runs)

    return {
        "timing": averaged,
        "wall_timing_ms": wall,
        "memory": memory,
    }


def run_case(
    exe,
    root,
    mesh_path,
    output_root,
    case_name,
    clusters,
    single_block_max_cells,
    args,
):
    runs = []
    case_root = output_root / case_name
    clean_path(case_root)
    case_root.mkdir(parents=True, exist_ok=True)

    for run_index in range(1, args.repeat + 1):
        run_dir = case_root / f"run_{run_index}"
        run_dir.mkdir(parents=True, exist_ok=True)
        source_mesh = run_dir / "source.mesh"
        blocks_dir = run_dir / "blocks"
        detail_path = run_dir / "timing_detail.txt"

        cmd = [
            str(exe),
            str(mesh_path),
            str(source_mesh),
            str(blocks_dir),
            str(clusters),
            "--target-cells-per-block",
            str(args.target_cells_per_block),
            "--single-block-max-cells",
            str(single_block_max_cells),
        ]
        if args.algorithm == "subdivision":
            cmd += ["--profile-subdivide", "--no-subdivide-output"]
        else:
            cmd += [
                "--profile-smooth", "--no-smooth-output",
                "--smooth-iterations", str(args.smooth_iterations), "--smooth-lambda", str(args.smooth_lambda),
            ]
            if args.smooth_move_boundary:
                cmd.append("--smooth-move-boundary")

        if not args.no_profile_memory:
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

        detail_path.write_text(output, encoding="utf-8")
        timing = parse_breakdown_output(output, args.algorithm)
        if "operation_ms" not in timing:
            raise RuntimeError(f"Missing {args.algorithm} timing. See {detail_path}")
        wall_timing = {
            "test_executable": executable_wall_ms,
            "user_compute": user_compute_wall_ms(executable_wall_ms, parse_timing(output)),
        }
        runs.append(
            {
                "run": run_index,
                "command": [str(item) for item in cmd],
                "timing": timing,
                "wall_timing_ms": wall_timing,
                "memory": memory_metrics,
                "detail": str(detail_path),
            }
        )

    result = {
        "case": case_name,
        "algorithm": args.algorithm,
        "clusters_arg": str(clusters),
        "single_block_max_cells": single_block_max_cells,
        "target_cells_per_block": args.target_cells_per_block,
        "runs": runs,
        "average": average_runs(runs),
    }
    if args.algorithm == "laplacian" and args.write_smooth:
        export_path = case_root / "after_smooth.mesh"
        export_cmd = [flag for flag in cmd if flag != "--no-smooth-output"]
        export_cmd += ["--smooth", "--smooth-output", str(export_path)]
        export_log = case_root / "export.log"
        exported, _ = timed_run_command(export_cmd, cwd=root, capture=True, echo=False, print_captured=False)
        export_log.write_text(exported, encoding="utf-8")
        result.update(smoothed_mesh=str(export_path), export_log=str(export_log))
    return result


def value_or_blank(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return value


def count_or_blank(value):
    if value is None:
        return ""
    if isinstance(value, (int, float)):
        return str(int(round(value)))
    return str(value)


def row_for_case(model, case, baseline_row=None):
    avg = case["average"]
    timing = avg["timing"]
    wall = avg["wall_timing_ms"]
    memory = avg["memory"]
    row = {
        "model": model,
        "algorithm": case["algorithm"],
        "case": case["case"],
        "device": "gpu",
        "clusters_arg": case["clusters_arg"],
        "target_cells_per_block": case["target_cells_per_block"],
        "single_block_max_cells": case["single_block_max_cells"],
        "user_compute_wall_ms": wall.get("user_compute"),
        "test_executable_wall_ms": wall.get("test_executable"),
        "peak_cpu_working_set_mb": memory.get("peak_cpu_working_set_mb"),
        "peak_cpu_private_mb": memory.get("peak_cpu_private_mb"),
        "peak_gpu_memory_mb": memory.get("peak_gpu_used_mb"),
        "gpu_memory_source": memory.get("gpu_memory_source"),
    }
    row.update(timing)
    if isinstance(row.get("user_compute_wall_ms"), (int, float)):
        read_ms = row.get("read_mesh_ms")
        if isinstance(read_ms, (int, float)):
            row["wall_excluding_read_ms"] = max(0.0, row["user_compute_wall_ms"] - read_ms)

    if baseline_row is not None:
        baseline_wall = baseline_row.get("user_compute_wall_ms")
        wall_value = row.get("user_compute_wall_ms")
        if isinstance(baseline_wall, (int, float)) and baseline_wall > 0 and isinstance(wall_value, (int, float)):
            row["wall_ratio_vs_unblocked"] = wall_value / baseline_wall

        baseline_operation = baseline_row.get("operation_ms")
        operation_value = row.get("operation_ms")
        if (
            isinstance(baseline_operation, (int, float))
            and baseline_operation > 0
            and isinstance(operation_value, (int, float))
            and operation_value > 0
        ):
            row["operation_ratio_vs_unblocked"] = operation_value / baseline_operation
            row["operation_speedup_vs_unblocked"] = baseline_operation / operation_value
            if case["algorithm"] == "subdivision":
                row["subdivide_ratio_vs_unblocked"] = row["operation_ratio_vs_unblocked"]
                row["subdivide_speedup_vs_unblocked"] = row["operation_speedup_vs_unblocked"]

        baseline_gpu = baseline_row.get("peak_gpu_memory_mb")
        gpu_value = row.get("peak_gpu_memory_mb")
        if (
            row["gpu_memory_source"] and row["gpu_memory_source"] == baseline_row["gpu_memory_source"]
            and isinstance(baseline_gpu, (int, float)) and baseline_gpu > 0 and isinstance(gpu_value, (int, float))
        ):
            row["gpu_memory_ratio_vs_unblocked"] = gpu_value / baseline_gpu
            row["gpu_memory_reduction_percent_vs_unblocked"] = (1.0 - gpu_value / baseline_gpu) * 100.0

    return row


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: value_or_blank(row.get(field)) for field in CSV_FIELDS})


def write_text_summary(path, rows, detail_root, algorithm):
    lines = []
    lines.append(f"{ALGORITHM_LABELS[algorithm]} reviewer breakdown")
    lines.append("")
    lines.append("Note: component timings are diagnostic costs. In blocked mode, CPU preparation,")
    lines.append("CPU remapping/assembly, GPU kernels, and transfers can overlap across in-flight")
    lines.append("blocks, so component timings are not additive and do not reconstruct wall time.")
    if algorithm == "subdivision":
        lines.append("Pk/Lk/Ok sub-steps are accumulated over processed blocks; block/TCSR build and")
        lines.append("subdivision wall remain elapsed wall-clock stage timings.")
    else:
        lines.append("Processed blocks and stage timings cover all smoothing iterations.")
    lines.append("")
    for row in rows:
        lines.append(f"Case: {row['case']}")
        lines.append(f"  blocks: {count_or_blank(row.get('processed_blocks'))}")
        if algorithm == "subdivision":
            lines.append(f"  pipeline depth: {count_or_blank(row.get('pipeline_depth'))}")
        else:
            lines.append(f"  iterations: {count_or_blank(row.get('iterations'))}")
        lines.append(f"  operation wall (excludes mesh read/global-id prepass): {value_or_blank(row.get('operation_ms'))} ms")
        lines.append(f"  wall excluding mesh read: {value_or_blank(row.get('wall_excluding_read_ms'))} ms")
        lines.append(f"  process wall including mesh read: {value_or_blank(row.get('user_compute_wall_ms'))} ms")
        lines.append(f"  peak GPU memory: {value_or_blank(row.get('peak_gpu_memory_mb'))} MiB")
        lines.append(f"  peak CPU working set: {value_or_blank(row.get('peak_cpu_working_set_mb'))} MB")
        if algorithm == "laplacian":
            for label, key in (
                ("build boundary", "build_boundary_ms"),
                ("build block structures", "build_block_structures_ms"),
                ("smooth vertices", "smooth_vertices_ms"),
                ("merge blocks", "merge_blocks_ms"),
            ):
                lines.append(f"  {label}: {value_or_blank(row.get(key))} ms")
        else:
            for label, key in SUBDIVISION_TEXT_FIELDS:
                lines.append(f"  {label}: {value_or_blank(row.get(key))} ms")
        if row.get("wall_ratio_vs_unblocked") not in (None, ""):
            lines.append(f"  process-wall ratio vs unblocked: {value_or_blank(row.get('wall_ratio_vs_unblocked'))}")
        if row.get("operation_speedup_vs_unblocked") not in (None, ""):
            lines.append(f"  operation speedup vs unblocked: {value_or_blank(row.get('operation_speedup_vs_unblocked'))}x")
        if row.get("gpu_memory_reduction_percent_vs_unblocked") not in (None, ""):
            lines.append(
                "  GPU memory reduction vs unblocked: "
                f"{value_or_blank(row.get('gpu_memory_reduction_percent_vs_unblocked'))}%"
            )
        lines.append("")
    lines.append(f"Raw timing details: {detail_root}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    script_begin = time.perf_counter()
    parser = argparse.ArgumentParser(
        description="Break down timings and memory for single-block and blocked CC subdivision or Laplacian smoothing."
    )
    parser.add_argument("mesh", help="Input .mesh file. Bare names resolve under input/.")
    parser.add_argument("--algorithm", choices=ALGORITHM_LABELS, default="subdivision")
    parser.add_argument("--blocked-clusters", help="Default: auto for subdivision and 32 for Laplacian.")
    parser.add_argument("--target-cells-per-block", type=int, default=200000)
    parser.add_argument(
        "--single-block-max-cells",
        "--blocked-single-block-max-cells",
        type=int,
        default=0,
        help="Blocked case threshold. Default 0 forces partitioning when --blocked-clusters=auto.",
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--build-dir", default=None)
    parser.add_argument("--config", default="Release")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--no-profile-memory", action="store_true")
    parser.add_argument("--memory-sample-interval", type=float, default=0.1)
    parser.add_argument("--smooth-iterations", type=int, default=1)
    parser.add_argument("--smooth-lambda", type=float, default=0.5)
    parser.add_argument("--smooth-move-boundary", action="store_true")
    parser.add_argument("--write-smooth", action="store_true", help="Export one smoothed mesh per case in separate, unmeasured runs.")
    args = parser.parse_args()

    if args.repeat < 1:
        raise SystemExit("--repeat must be >= 1")
    if not 1 <= args.smooth_iterations < 2**32 or not math.isfinite(args.smooth_lambda) or not 0 < args.smooth_lambda <= 1:
        parser.error("Laplacian needs at least one iteration and a step size in (0, 1].")
    if args.algorithm == "subdivision" and (
        args.smooth_iterations != 1 or args.smooth_lambda != 0.5 or args.smooth_move_boundary or args.write_smooth
    ):
        parser.error("Smoothing options require --algorithm laplacian.")
    if args.blocked_clusters is None:
        args.blocked_clusters = "auto" if args.algorithm == "subdivision" else "32"

    root = Path(__file__).resolve().parents[1]
    mesh_path = resolve_mesh_path(root, args.mesh).resolve()
    output_root = (
        Path(args.output_root)
        if args.output_root is not None
        else root / "output" / f"reviewer_{args.algorithm}_breakdown" / mesh_path.stem
    )
    if not output_root.is_absolute():
        output_root = root / output_root
    output_root.mkdir(parents=True, exist_ok=True)

    build_dir = root / (args.build_dir or "build")
    build_log_path = output_root / "build.log"
    if not args.skip_build:
        configure_output, configure_wall_ms = timed_run_command(
            configure_command(build_dir),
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

    profile_memory = not args.no_profile_memory
    cases = [
        run_case(
            exe,
            root,
            mesh_path,
            output_root,
            "unblocked_k1",
            "1",
            2000000,
            args,
        ),
        run_case(
            exe,
            root,
            mesh_path,
            output_root,
            "blocked",
            args.blocked_clusters,
            args.single_block_max_cells,
            args,
        ),
    ]

    rows = []
    baseline_row = row_for_case(mesh_path.stem, cases[0])
    rows.append(baseline_row)
    for case in cases[1:]:
        rows.append(row_for_case(mesh_path.stem, case, baseline_row))

    csv_path = output_root / "component_breakdown.csv"
    json_path = output_root / "component_breakdown.json"
    txt_path = output_root / "component_breakdown.txt"
    write_csv(csv_path, rows)
    write_text_summary(txt_path, rows, output_root, args.algorithm)

    summary = {
        "input": str(mesh_path),
        "algorithm": args.algorithm,
        "device": "gpu",
        "repeat": args.repeat,
        "profile_memory": profile_memory,
        "memory_sample_interval": args.memory_sample_interval,
        "configure_wall_ms": configure_wall_ms,
        "build_wall_ms": build_wall_ms,
        "script_total_ms": (time.perf_counter() - script_begin) * 1000.0,
        "note": (
            "Component timings are diagnostic. In blocked mode, stages overlap across "
            "in-flight blocks and are not additive."
        ),
        "cases": cases,
        "rows": rows,
        "csv": str(csv_path),
        "text": str(txt_path),
        "build_log": str(build_log_path) if not args.skip_build else None,
    }
    if args.algorithm == "laplacian":
        summary["smoothing"] = {
            "iterations": args.smooth_iterations,
            "lambda": args.smooth_lambda,
            "move_boundary": args.smooth_move_boundary,
        }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"{ALGORITHM_LABELS[args.algorithm]} Reviewer Breakdown")
    for row in rows:
        print(f"{row['case']}")
        print(f"  blocks: {count_or_blank(row.get('processed_blocks'))}")
        print(f"  operation wall: {value_or_blank(row.get('operation_ms'))} ms")
        print(f"  wall excluding read: {value_or_blank(row.get('wall_excluding_read_ms'))} ms")
        print(f"  process wall incl. read: {value_or_blank(row.get('user_compute_wall_ms'))} ms")
        print(f"  peak GPU memory: {value_or_blank(row.get('peak_gpu_memory_mb'))} MiB")
        print(f"  peak CPU working set: {value_or_blank(row.get('peak_cpu_working_set_mb'))} MB")
    blocked_blocks = rows[1].get("processed_blocks") if len(rows) > 1 else None
    blocks_in_single_path = args.smooth_iterations if args.algorithm == "laplacian" else 1
    if isinstance(blocked_blocks, (int, float)) and blocked_blocks <= blocks_in_single_path:
        print(
            "[warning] blocked case processed only one block; use --blocked-clusters N "
            "or a smaller --target-cells-per-block for this mesh."
        )
    print(f"[csv] {csv_path}")
    print(f"[txt] {txt_path}")
    print(f"[json] {json_path}")


if __name__ == "__main__":
    main()
