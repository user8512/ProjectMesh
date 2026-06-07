import argparse
import json
import math
import subprocess
import sys
from pathlib import Path


DEFAULT_SHARED_BYTES = 98304
REGULAR_HEX_SHARED_BYTES_PER_CELL = 395.0
SAFETY_FACTOR = 0.50


def read_hexahedra_count(mesh_path):
    with mesh_path.open("r", encoding="utf-8", errors="ignore") as file:
        for line in file:
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0].lower() == "hexahedra":
                if len(parts) > 1:
                    return int(parts[1])
                for count_line in file:
                    stripped = count_line.strip()
                    if stripped:
                        return int(stripped.split()[0])
    raise SystemExit(f"Could not find Hexahedra count in {mesh_path}")


def estimate_shared_target_cells(shared_bytes, safety_factor):
    usable_bytes = max(0.0, float(shared_bytes) * float(safety_factor))
    return max(16, int(usable_bytes // REGULAR_HEX_SHARED_BYTES_PER_CELL))


def run_pipeline(root, mesh, output_root, args, shared_memory, target_cells):
    cmd = [
        sys.executable,
        str(root / "test" / "run_full_pipeline.py"),
        str(mesh),
        "--device",
        "gpu",
        "--clusters",
        "auto",
        "--target-cells-per-block",
        str(target_cells),
        "--single-block-max-cells",
        "0",
        "--no-subdiv-output",
        "--output-root",
        str(output_root),
        "--config",
        args.config,
    ]
    if args.skip_build:
        cmd.append("--skip-build")
    if args.build_dir:
        cmd += ["--build-dir", args.build_dir]
    if shared_memory:
        cmd.append("--shared-memory-subdiv")
        cmd += ["--shared-memory-bytes", str(args.shared_memory_bytes)]
    print("[run]", " ".join(str(part) for part in cmd))
    subprocess.run(cmd, cwd=root, check=True)
    summary_path = output_root / "summary.json"
    return json.loads(summary_path.read_text(encoding="utf-8"))


def read_detail_counters(summary):
    detail = summary.get("detail")
    if not detail:
        return {}
    detail_path = Path(detail)
    if not detail_path.exists():
        return {}
    counters = {}
    for line in detail_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = line.strip()
        if ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        key = key.strip()
        value = value.strip().split()
        if not value:
            continue
        if key in {"processed blocks", "pipeline depth"}:
            try:
                counters[key.replace(" ", "_")] = int(value[0])
            except ValueError:
                pass
    return counters


def pick_timing(summary):
    wall = summary.get("wall_timing_ms", {})
    timing = summary.get("timing_ms", {})
    result = {
        "user_compute_wall_ms": wall.get("user compute"),
        "subdivide_mesh_ms": timing.get("subdivide mesh"),
        "block_total_ms": timing.get("block total"),
        "block_point_compute_ms": timing.get("block point compute"),
        "build_block_structures_ms": timing.get("build block structures"),
        "merge_dedup_ms": timing.get("merge/dedup"),
    }
    result.update(read_detail_counters(summary))
    return result


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare the default block pipeline against many small blocks that fit "
            "the experimental shared-memory point stage."
        )
    )
    parser.add_argument("mesh", type=Path, help="Input .mesh file.")
    parser.add_argument(
        "--baseline-target-cells",
        type=int,
        default=200000,
        help="Baseline target cells per block, with shared memory disabled.",
    )
    parser.add_argument(
        "--shared-target-cells",
        type=int,
        default=None,
        help="Override the estimated shared-memory target cells per block.",
    )
    parser.add_argument(
        "--shared-memory-bytes",
        type=int,
        default=DEFAULT_SHARED_BYTES,
        help="Shared-memory budget used for the estimate and passed to the CUDA path.",
    )
    parser.add_argument(
        "--safety-factor",
        type=float,
        default=SAFETY_FACTOR,
        help="Fraction of shared-memory budget used by the per-cell estimate.",
    )
    parser.add_argument("--output-root", type=Path, default=Path("output") / "shared_memory_compare")
    parser.add_argument("--build-dir", default=None, help="Forwarded to run_full_pipeline.py.")
    parser.add_argument("--config", default="Release", help="Forwarded to run_full_pipeline.py.")
    parser.add_argument("--skip-build", action="store_true", help="Forwarded to run_full_pipeline.py.")
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    mesh = args.mesh
    if not mesh.is_absolute():
        mesh = root / mesh
    if not mesh.exists():
        raise SystemExit(f"Mesh not found: {mesh}")

    cell_count = read_hexahedra_count(mesh)
    shared_target = args.shared_target_cells or estimate_shared_target_cells(
        args.shared_memory_bytes,
        args.safety_factor,
    )
    baseline_blocks = math.ceil(cell_count / args.baseline_target_cells)
    shared_blocks = math.ceil(cell_count / shared_target)

    output_root = args.output_root
    if not output_root.is_absolute():
        output_root = root / output_root
    output_root.mkdir(parents=True, exist_ok=True)

    print("Experiment")
    print(f"  mesh: {mesh}")
    print(f"  cells: {cell_count}")
    print(f"  baseline target cells/block: {args.baseline_target_cells} (~{baseline_blocks} blocks)")
    print(
        "  shared-memory target cells/block: "
        f"{shared_target} (~{shared_blocks} blocks, "
        f"{args.shared_memory_bytes} B * {args.safety_factor:.2f} / "
        f"{REGULAR_HEX_SHARED_BYTES_PER_CELL:.0f} B per regular hex)"
    )

    baseline = run_pipeline(
        root,
        mesh,
        output_root / "baseline_global_memory",
        args,
        shared_memory=False,
        target_cells=args.baseline_target_cells,
    )
    shared = run_pipeline(
        root,
        mesh,
        output_root / "small_blocks_shared_memory",
        args,
        shared_memory=True,
        target_cells=shared_target,
    )

    result = {
        "mesh": str(mesh),
        "cell_count": cell_count,
        "baseline_target_cells": args.baseline_target_cells,
        "baseline_estimated_blocks": baseline_blocks,
        "shared_memory_bytes": args.shared_memory_bytes,
        "shared_memory_safety_factor": args.safety_factor,
        "shared_regular_hex_bytes_per_cell_estimate": REGULAR_HEX_SHARED_BYTES_PER_CELL,
        "shared_target_cells": shared_target,
        "shared_estimated_blocks": shared_blocks,
        "baseline": pick_timing(baseline),
        "small_blocks_shared_memory": pick_timing(shared),
    }
    base_wall = result["baseline"]["user_compute_wall_ms"]
    shared_wall = result["small_blocks_shared_memory"]["user_compute_wall_ms"]
    if base_wall and shared_wall:
        result["shared_vs_baseline_wall_speedup"] = base_wall / shared_wall

    result_path = output_root / "comparison_summary.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("Result")
    print(f"  baseline user compute wall: {base_wall:.3f} ms" if base_wall else "  baseline user compute wall: n/a")
    print(
        f"  shared-memory user compute wall: {shared_wall:.3f} ms"
        if shared_wall
        else "  shared-memory user compute wall: n/a"
    )
    if "shared_vs_baseline_wall_speedup" in result:
        print(f"  speedup: {result['shared_vs_baseline_wall_speedup']:.3f}x")
    print(f"  summary: {result_path}")


if __name__ == "__main__":
    main()
