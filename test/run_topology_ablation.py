import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from compare_kmeans_partition import (
    build_face_adjacency,
    compute_metrics,
    read_mesh_cells,
    read_core_labels,
    resolve_mesh_path,
)
from run_full_pipeline import clean_path, configure_command, executable_path, timed_run_command


DEFAULT_CASES = [
    ("baseline", {}),
    ("no_seed", {"seed": 0.0}),
    ("no_boundary", {"boundary": 0.0}),
    ("no_tip", {"tip": 0.0}),
    ("no_centroid", {"centroid": 0.0}),
    ("no_size", {"size": 0.0}),
]

WEIGHT_ENV = {
    "seed": "PROJECTMESH_PARTITION_WEIGHT_SEED",
    "boundary": "PROJECTMESH_PARTITION_WEIGHT_BOUNDARY",
    "tip": "PROJECTMESH_PARTITION_WEIGHT_TIP",
    "centroid": "PROJECTMESH_PARTITION_WEIGHT_CENTROID",
    "size": "PROJECTMESH_PARTITION_WEIGHT_SIZE",
}

ENV_PARAM_KEYS = {
    **WEIGHT_ENV,
    "kmeans_iterations": "PROJECTMESH_KMEANS_ITERATIONS",
    "kmeans_convergence_epsilon": "PROJECTMESH_KMEANS_CONVERGENCE_EPSILON",
    "grow_threads": "PROJECTMESH_TOPOLOGY_GROW_THREADS",
    "grow_parallel_frontier": "PROJECTMESH_TOPOLOGY_GROW_PARALLEL_FRONTIER",
}

HEX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)

HEX_FACES = (
    (0, 3, 2, 1),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (1, 2, 6, 5),
    (2, 3, 7, 6),
    (3, 0, 4, 7),
)


def run_captured(cmd, cwd, env):
    begin = time.perf_counter()
    result = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=True,
    )
    return result.stdout, (time.perf_counter() - begin) * 1000.0


def parse_value(text):
    lower = text.lower()
    if lower in ("true", "yes", "on"):
        return True
    if lower in ("false", "no", "off"):
        return False
    try:
        if any(ch in text for ch in (".", "e", "E")):
            return float(text)
        return int(text)
    except ValueError:
        return text


def parse_case_spec(spec):
    if ":" not in spec:
        return spec, {}
    name, raw_params = spec.split(":", 1)
    params = {}
    for item in raw_params.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise SystemExit(f"Bad --case item without '=': {item}")
        key, value = item.split("=", 1)
        params[key.strip().replace("-", "_")] = parse_value(value.strip())
    return name.strip(), params


def parse_ms_fields(output):
    data = {}
    section = None
    for line in output.splitlines():
        stripped = line.strip()
        if stripped == "subdivide detail":
            section = "subdivide"
            continue
        if ":" not in stripped:
            continue

        key, value = stripped.split(":", 1)
        key = key.strip()
        value = value.strip()
        if key in ("source vertices", "source cells", "subdivided vertices", "subdivided cells"):
            try:
                data[key.replace(" ", "_")] = int(value)
            except ValueError:
                pass
            continue
        if key in ("processed blocks", "pipeline depth", "kmeans iterations"):
            try:
                data[key.replace(" ", "_")] = int(value)
            except ValueError:
                pass
            continue
        if " ms" not in value:
            continue
        try:
            ms = float(value.split()[0])
        except ValueError:
            continue
        normalized = key.replace(" ", "_").replace("/", "_").replace("-", "_") + "_ms"
        data[normalized] = ms
        if section == "subdivide":
            data[f"subdivide_{normalized}"] = ms
    return data


def core_assignment_summary(blocks_dir):
    cell_to_block, _, total_core, _ = read_core_labels(blocks_dir)
    digest = hashlib.sha256()
    for cell_id in sorted(cell_to_block):
        digest.update(int(cell_id).to_bytes(8, "little", signed=False))
        digest.update(int(cell_to_block[cell_id]).to_bytes(4, "little", signed=False))
    return {
        "hash": digest.hexdigest(),
        "total_core": total_core,
        "cell_to_block": cell_to_block,
    }


def read_block_label_counts(label_path):
    core = 0
    ribbon = 0
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) < 3:
                continue
            if int(fields[2]) == 1:
                core += 1
            else:
                ribbon += 1
    return core, ribbon


def read_block_mesh_stats(mesh_path):
    with open(mesh_path, "r", encoding="utf-8") as f:
        tokens = f.read().split()

    vertex_count = 0
    hexes = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        i += 1
        if token == "Vertices":
            vertex_count = int(tokens[i])
            i += 1 + 4 * vertex_count
        elif token == "Hexahedra":
            cell_count = int(tokens[i])
            i += 1
            for _ in range(cell_count):
                hexes.append(tuple(int(tokens[i + j]) - 1 for j in range(8)))
                i += 9
        elif token == "End":
            break
        elif token in ("MeshVersionFormatted", "Dimension"):
            i += 1

    edges = set()
    face_counts = {}
    for cell in hexes:
        for a, b in HEX_EDGES:
            edge = tuple(sorted((cell[a], cell[b])))
            edges.add(edge)
        for face in HEX_FACES:
            key = tuple(sorted(cell[v] for v in face))
            face_counts[key] = face_counts.get(key, 0) + 1

    return {
        "local_vertices": vertex_count,
        "local_cells": len(hexes),
        "local_edges": len(edges),
        "local_faces": len(face_counts),
        "local_boundary_faces": sum(1 for count in face_counts.values() if count == 1),
    }


def value_summary(values):
    values = [value for value in values if isinstance(value, (int, float))]
    if not values:
        return {}
    avg = sum(values) / len(values)
    variance = sum((value - avg) * (value - avg) for value in values) / len(values)
    return {
        "min": min(values),
        "max": max(values),
        "mean": avg,
        "sum": sum(values),
        "cv": (variance ** 0.5) / avg if avg else 0.0,
    }


def compute_block_level_stats(blocks_dir, include_mesh_stats):
    label_files = sorted(blocks_dir.glob("block_*_labels.txt"))
    per_block = []
    for block_index, label_path in enumerate(label_files):
        core, ribbon = read_block_label_counts(label_path)
        block = {
            "block": block_index,
            "core_cells": core,
            "ribbon_cells": ribbon,
            "total_cells": core + ribbon,
            "ribbon_to_core": ribbon / core if core else 0.0,
        }
        mesh_path = label_path.with_name(label_path.name.replace("_labels.txt", ".mesh"))
        if include_mesh_stats and mesh_path.exists():
            block.update(read_block_mesh_stats(mesh_path))
        per_block.append(block)

    summary = {}
    for key in (
        "core_cells",
        "ribbon_cells",
        "total_cells",
        "ribbon_to_core",
        "local_vertices",
        "local_cells",
        "local_edges",
        "local_faces",
        "local_boundary_faces",
    ):
        stats = value_summary(block.get(key) for block in per_block)
        for stat_name, value in stats.items():
            summary[f"block_{key}_{stat_name}"] = value
    summary["block_count"] = len(per_block)
    summary["has_mesh_stats"] = bool(
        per_block and all("local_vertices" in block for block in per_block)
    )
    return {"summary": summary, "per_block": per_block}


def compare_assignments(reference, current):
    if reference is None or current is None:
        return None
    changed = 0
    missing = 0
    for cell_id, block_id in reference.items():
        other = current.get(cell_id)
        if other is None:
            missing += 1
        elif other != block_id:
            changed += 1
    extra = sum(1 for cell_id in current if cell_id not in reference)
    return {
        "changed_core_cells": changed,
        "missing_core_cells": missing,
        "extra_core_cells": extra,
        "changed_core_ratio": changed / len(reference) if reference else 0.0,
    }


def case_environment(args, params):
    env = os.environ.copy()
    env["PROJECTMESH_PARTITION_METHOD"] = "topology-aware"
    env["PROJECTMESH_TRACE_CLUSTERING"] = "1"
    env["PROJECTMESH_KMEANS_ITERATIONS"] = str(args.kmeans_iterations)
    env["PROJECTMESH_KMEANS_CONVERGENCE_EPSILON"] = str(args.kmeans_convergence_epsilon)
    for key, env_name in ENV_PARAM_KEYS.items():
        if key in params:
            env[env_name] = str(params[key])
    return env


def add_param_flags(cmd, params):
    if params.get("enable_boundary_refinement") is True:
        cmd.append("--enable-boundary-refinement")
    elif params.get("enable_boundary_refinement") is False:
        cmd.append("--disable-boundary-refinement")

    if params.get("enable_connected_repair") is True:
        cmd.append("--enable-connected-repair")
    elif params.get("enable_connected_repair") is False:
        cmd.append("--disable-connected-repair")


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


def run_partition_case(exe, root, mesh_path, case_dir, case_name, params, adjacency, args):
    partition_dir = case_dir / "partition"
    blocks_dir = partition_dir / "blocks"
    clean_path(partition_dir)
    blocks_dir.mkdir(parents=True, exist_ok=True)

    cmd = base_command(exe, mesh_path, partition_dir, args.clusters, args)
    cmd.append("--write-blocks" if args.block_mesh_stats else "--write-block-labels")
    add_param_flags(cmd, params)

    output, wall_ms = run_captured(cmd, root, case_environment(args, params))
    log_path = partition_dir / "partition.log"
    log_path.write_text(output, encoding="utf-8")

    label_files = sorted(blocks_dir.glob("block_*_labels.txt"))
    output_mode = "blocks" if args.block_mesh_stats else "labels"
    if not label_files:
        if not args.allow_write_blocks_fallback:
            raise RuntimeError(f"No label files produced for case {case_name}: {blocks_dir}")
        clean_path(partition_dir)
        blocks_dir.mkdir(parents=True, exist_ok=True)
        cmd = base_command(exe, mesh_path, partition_dir, args.clusters, args)
        cmd.append("--write-blocks")
        add_param_flags(cmd, params)
        output, wall_ms = run_captured(cmd, root, case_environment(args, params))
        log_path.write_text(output, encoding="utf-8")
        output_mode = "blocks"

    metrics = compute_metrics(blocks_dir, adjacency)
    assignment = core_assignment_summary(blocks_dir)
    block_stats = compute_block_level_stats(blocks_dir, args.block_mesh_stats)
    timing = parse_ms_fields(output)
    return {
        "command": [str(item) for item in cmd],
        "output_mode": output_mode,
        "wall_ms": wall_ms,
        "log": str(log_path),
        "blocks_dir": str(blocks_dir),
        "timing": timing,
        "metrics": metrics,
        "block_stats": block_stats,
        "assignment_hash": assignment["hash"],
        "total_core": assignment["total_core"],
        "_cell_to_block": assignment["cell_to_block"],
        "confirmed_topology_aware": (
            "topology adjacency:" in output and "topology grow:" in output
        ),
    }


def run_subdivide_case(exe, root, mesh_path, case_dir, case_name, params, args):
    subdivide_dir = case_dir / "subdivide"
    clean_path(subdivide_dir)
    subdivide_dir.mkdir(parents=True, exist_ok=True)

    cmd = base_command(exe, mesh_path, subdivide_dir, args.clusters, args)
    cmd += [
        "--profile-subdivide",
        "--subdivide-device",
        args.device,
        "--subdivision-levels",
        str(args.subdivision_levels),
        "--no-subdivide-output",
    ]
    add_param_flags(cmd, params)

    output, wall_ms = run_captured(cmd, root, case_environment(args, params))
    log_path = subdivide_dir / "subdivide.log"
    log_path.write_text(output, encoding="utf-8")
    timing = parse_ms_fields(output)
    return {
        "command": [str(item) for item in cmd],
        "wall_ms": wall_ms,
        "log": str(log_path),
        "timing": timing,
        "confirmed_topology_aware": (
            "topology adjacency:" in output and "topology grow:" in output
        ),
    }


def mean(values):
    values = [value for value in values if isinstance(value, (int, float))]
    return sum(values) / len(values) if values else None


def summarize_case(case_results, reference_assignments):
    partition_timings = [run["partition"]["timing"] for run in case_results]
    subdivide_timings = [run["subdivide"]["timing"] for run in case_results]
    metrics = [run["partition"]["metrics"] for run in case_results]
    block_summaries = [run["partition"]["block_stats"]["summary"] for run in case_results]
    assignment_comparisons = [
        compare_assignments(reference_assignments, run["partition"].get("_cell_to_block"))
        for run in case_results
    ]
    summary = {
        "partition_ms": mean(t.get("partition_ms") for t in partition_timings),
        "topology_adjacency_ms": mean(t.get("topology_adjacency_ms") for t in partition_timings),
        "topology_grow_ms": mean(t.get("topology_grow_ms") for t in partition_timings),
        "mesh_blocks_ms": mean(t.get("mesh_blocks_ms") for t in partition_timings),
        "subdivide_mesh_ms": mean(t.get("subdivide_mesh_ms") for t in subdivide_timings),
        "build_block_structures_ms": mean(t.get("build_block_structures_ms") for t in subdivide_timings),
        "subdivide_partition_ms": mean(t.get("partition_ms") for t in subdivide_timings),
        "processed_blocks": mean(t.get("processed_blocks") for t in subdivide_timings),
        "components": mean(m.get("components") for m in metrics),
        "cvs": mean(m.get("cvs") for m in metrics),
        "rcut": mean(m.get("rcut") for m in metrics),
        "redundancy": mean(m.get("redundancy") for m in metrics),
        "assignment_hash": case_results[0]["partition"].get("assignment_hash") if case_results else None,
        "changed_core_cells_vs_baseline": mean(
            c.get("changed_core_cells") for c in assignment_comparisons if c is not None
        ),
        "changed_core_ratio_vs_baseline": mean(
            c.get("changed_core_ratio") for c in assignment_comparisons if c is not None
        ),
    }
    block_keys = sorted({key for item in block_summaries for key in item})
    for key in block_keys:
        if key in ("has_mesh_stats",):
            summary[key] = all(bool(item.get(key)) for item in block_summaries)
        elif key in ("block_count",):
            summary[key] = mean(item.get(key) for item in block_summaries)
        else:
            summary[key] = mean(item.get(key) for item in block_summaries)
    return summary


def format_float(value):
    return "n/a" if value is None else f"{value:.3f}"


def print_table(summaries):
    print(
        f"{'case':>18} {'part_ms':>12} {'adj_ms':>12} {'grow_ms':>12} "
        f"{'subdiv_ms':>12} {'block_build_ms':>15} {'C':>8} {'CVs':>8} "
        f"{'Rcut_%':>10} {'Rred_%':>10} {'chg_%':>8} "
        f"{'max_core':>10} {'max_rib':>10} {'max_verts':>10} {'max_edges':>10}"
    )
    for name, summary in summaries:
        print(
            f"{name:>18} "
            f"{format_float(summary.get('partition_ms')):>12} "
            f"{format_float(summary.get('topology_adjacency_ms')):>12} "
            f"{format_float(summary.get('topology_grow_ms')):>12} "
            f"{format_float(summary.get('subdivide_mesh_ms')):>12} "
            f"{format_float(summary.get('build_block_structures_ms')):>15} "
            f"{format_float(summary.get('components')):>8} "
            f"{format_float(summary.get('cvs')):>8} "
            f"{format_float(summary.get('rcut')):>10} "
            f"{format_float(summary.get('redundancy')):>10} "
            f"{format_float((summary.get('changed_core_ratio_vs_baseline') or 0.0) * 100.0):>8} "
            f"{format_float(summary.get('block_core_cells_max')):>10} "
            f"{format_float(summary.get('block_ribbon_cells_max')):>10} "
            f"{format_float(summary.get('block_local_vertices_max')):>10} "
            f"{format_float(summary.get('block_local_edges_max')):>10}"
        )


def write_csv(path, summaries):
    fields = [
        "case",
        "partition_ms",
        "topology_adjacency_ms",
        "topology_grow_ms",
        "mesh_blocks_ms",
        "subdivide_mesh_ms",
        "build_block_structures_ms",
        "subdivide_partition_ms",
        "processed_blocks",
        "components",
        "cvs",
        "rcut",
        "redundancy",
        "assignment_hash",
        "changed_core_cells_vs_baseline",
        "changed_core_ratio_vs_baseline",
        "block_count",
        "has_mesh_stats",
        "block_core_cells_min",
        "block_core_cells_max",
        "block_core_cells_mean",
        "block_core_cells_cv",
        "block_ribbon_cells_min",
        "block_ribbon_cells_max",
        "block_ribbon_cells_mean",
        "block_ribbon_cells_cv",
        "block_total_cells_min",
        "block_total_cells_max",
        "block_total_cells_mean",
        "block_total_cells_cv",
        "block_ribbon_to_core_min",
        "block_ribbon_to_core_max",
        "block_ribbon_to_core_mean",
        "block_ribbon_to_core_cv",
        "block_local_vertices_min",
        "block_local_vertices_max",
        "block_local_vertices_mean",
        "block_local_vertices_cv",
        "block_local_edges_min",
        "block_local_edges_max",
        "block_local_edges_mean",
        "block_local_edges_cv",
        "block_local_faces_min",
        "block_local_faces_max",
        "block_local_faces_mean",
        "block_local_faces_cv",
        "block_local_boundary_faces_min",
        "block_local_boundary_faces_max",
        "block_local_boundary_faces_mean",
        "block_local_boundary_faces_cv",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for name, summary in summaries:
            writer.writerow({"case": name, **summary})


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run topology-aware partition ablation cases and report partition metrics "
            "plus final Catmull-Clark subdivision time."
        )
    )
    parser.add_argument("mesh", help="Input .mesh path or bare name under input/.")
    parser.add_argument("-k", "--clusters", default="16", help="Block count, or auto.")
    parser.add_argument("--target-cells-per-block", type=int, default=200000)
    parser.add_argument("--single-block-max-cells", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--subdivision-levels", type=int, default=1)
    parser.add_argument("--kmeans-iterations", type=int, default=8)
    parser.add_argument("--kmeans-convergence-epsilon", type=float, default=1.0e-4)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--build-dir", default=None)
    parser.add_argument("--config", default="Release")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--keep-output", action="store_true")
    parser.add_argument(
        "--no-block-mesh-stats",
        dest="block_mesh_stats",
        action="store_false",
        help="Only write block labels and skip local vertex/edge/face statistics.",
    )
    parser.set_defaults(block_mesh_stats=True)
    parser.add_argument(
        "--case",
        action="append",
        default=None,
        help=(
            "Ablation case as name:key=value,key=value. Keys include seed, boundary, "
            "tip, centroid, size, kmeans_iterations, kmeans_convergence_epsilon, "
            "grow_threads, grow_parallel_frontier, enable_boundary_refinement, "
            "enable_connected_repair. May be repeated."
        ),
    )
    parser.add_argument(
        "--allow-write-blocks-fallback",
        action="store_true",
        help="If --write-block-labels fails to produce labels, rerun that case with --write-blocks.",
    )
    args = parser.parse_args()

    if args.repeat < 1:
        raise SystemExit("--repeat must be >= 1")
    if args.subdivision_levels < 1:
        raise SystemExit("--subdivision-levels must be >= 1")

    root = Path(__file__).resolve().parents[1]
    mesh_path = resolve_mesh_path(root, args.mesh)
    build_dir = root / (args.build_dir or ("build_cuda" if args.device == "gpu" else "build_cpu"))
    output_root = (
        Path(args.output_root)
        if args.output_root
        else root / "output" / f"{mesh_path.stem}_topology_ablation"
    )
    if not output_root.is_absolute():
        output_root = root / output_root

    output_root.mkdir(parents=True, exist_ok=True)
    if not args.keep_output:
        for path in (
            output_root / "summary.json",
            output_root / "summary.csv",
            output_root / "build.log",
        ):
            clean_path(path)

    if not args.skip_build:
        configure_output, _ = timed_run_command(
            configure_command(root, build_dir, args.device),
            cwd=root,
            capture=True,
            echo=False,
            print_captured=False,
        )
        build_output, _ = timed_run_command(
            ["cmake", "--build", str(build_dir), "--config", args.config, "--target", "meshblock_test"],
            cwd=root,
            capture=True,
            echo=False,
            print_captured=False,
        )
        (output_root / "build.log").write_text(configure_output + build_output, encoding="utf-8")

    exe = executable_path(build_dir, args.config)
    if not exe.exists():
        raise SystemExit(f"meshblock_test executable not found: {exe}")

    cases = [parse_case_spec(spec) for spec in args.case] if args.case else DEFAULT_CASES

    print(f"Reading mesh and building Python face adjacency: {mesh_path}", flush=True)
    cells = read_mesh_cells(mesh_path)
    adjacency = build_face_adjacency(cells)

    all_results = []
    summaries = []
    reference_assignments = None
    for case_name, params in cases:
        case_runs = []
        for run_index in range(1, args.repeat + 1):
            run_dir = output_root / case_name / f"run_{run_index:02d}"
            if run_dir.exists():
                shutil.rmtree(run_dir)
            run_dir.mkdir(parents=True, exist_ok=True)

            print(f"[case {case_name} run {run_index}] partition + metrics", flush=True)
            partition = run_partition_case(
                exe,
                root,
                mesh_path,
                run_dir,
                case_name,
                params,
                adjacency,
                args,
            )
            print(f"[case {case_name} run {run_index}] subdivide", flush=True)
            subdivide = run_subdivide_case(
                exe,
                root,
                mesh_path,
                run_dir,
                case_name,
                params,
                args,
            )
            if not partition["confirmed_topology_aware"] or not subdivide["confirmed_topology_aware"]:
                raise RuntimeError(f"Case {case_name} did not emit topology-aware trace markers")

            case_runs.append({
                "case": case_name,
                "params": params,
                "run": run_index,
                "partition": partition,
                "subdivide": subdivide,
            })
        if reference_assignments is None and case_runs:
            reference_assignments = case_runs[0]["partition"].get("_cell_to_block")
        summary = summarize_case(case_runs, reference_assignments)
        summaries.append((case_name, summary))
        for run in case_runs:
            run["partition"].pop("_cell_to_block", None)
        all_results.extend(case_runs)

    print("Topology-aware ablation")
    print(f"mesh: {mesh_path}")
    print(f"cells: {len(cells)}")
    print(f"clusters: {args.clusters}")
    print(f"repeat: {args.repeat}")
    print_table(summaries)

    summary_path = output_root / "summary.json"
    csv_path = output_root / "summary.csv"
    summary = {
        "input": str(mesh_path),
        "executable": str(exe),
        "device": args.device,
        "clusters": args.clusters,
        "target_cells_per_block": args.target_cells_per_block,
        "single_block_max_cells": args.single_block_max_cells,
        "subdivision_levels": args.subdivision_levels,
        "repeat": args.repeat,
        "cases": [{"name": name, "params": params} for name, params in cases],
        "results": all_results,
        "averages": {name: values for name, values in summaries},
        "csv": str(csv_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_csv(csv_path, summaries)
    print(f"[summary] {summary_path}")
    print(f"[csv] {csv_path}")


if __name__ == "__main__":
    main()
