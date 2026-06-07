import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


DEFAULT_TARGET_CELLS = 120
DEFAULT_SHARED_MEMORY_BYTES = 101376
DEFAULT_PIPELINE_DEPTH = 8


def resolve_mesh(root, mesh_arg):
    mesh = Path(mesh_arg)
    candidates = []
    if mesh.is_absolute():
        candidates.append(mesh)
    else:
        candidates.append(root / mesh)
        candidates.append(root / "input" / mesh)

    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise SystemExit(f"Mesh not found: {mesh_arg}")


def safe_stem(mesh_path):
    return mesh_path.stem.replace(" ", "_")


def parse_detail(detail_path):
    counters = {}
    if not detail_path or not detail_path.exists():
        return counters

    wanted_int = {
        "processed blocks": "processed_blocks",
        "pipeline depth": "pipeline_depth",
        "compressed shared point eligible calls": "compressed_shared_eligible",
        "compressed shared point used calls": "compressed_shared_used",
        "compressed shared point fallback calls": "compressed_shared_fallback",
        "compressed shared point max bytes": "compressed_shared_max_bytes",
        "compressed shared point limit bytes": "compressed_shared_limit_bytes",
    }
    wanted_float = {
        "block total": "block_total_ms",
        "block point compute": "block_point_compute_ms",
        "block child topology": "block_child_topology_ms",
        "block GPU download": "block_gpu_download_ms",
        "block build TCSR/TCSC": "block_build_tcsr_tcsc_ms",
        "merge/dedup": "merge_dedup_ms",
    }

    for line in detail_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = line.strip()
        if ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        key = key.strip()
        token = value.strip().split()
        if not token:
            continue
        if key in wanted_int:
            try:
                counters[wanted_int[key]] = int(float(token[0]))
            except ValueError:
                pass
        elif key in wanted_float:
            try:
                counters[wanted_float[key]] = float(token[0])
            except ValueError:
                pass
    return counters


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run the current best RxMesh-style shared-memory baseline: "
            "target=120, compressed shared-memory point stage, worker pool, depth=8."
        )
    )
    parser.add_argument("mesh", help="Input mesh file name or path, e.g. bunny_subdiv_2.mesh.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Output directory. Defaults to output/shared_memory_style_opt/<mesh_stem>_t120.",
    )
    parser.add_argument("--build-dir", default=None, help="Forwarded to run_full_pipeline.py.")
    parser.add_argument("--config", default="Release", help="Forwarded to run_full_pipeline.py.")
    parser.add_argument("--skip-build", action="store_true", help="Forwarded to run_full_pipeline.py.")
    parser.add_argument(
        "--target-cells-per-block",
        type=int,
        default=DEFAULT_TARGET_CELLS,
        help="Shared-memory-style tiny block target.",
    )
    parser.add_argument(
        "--shared-memory-bytes",
        type=int,
        default=DEFAULT_SHARED_MEMORY_BYTES,
        help="Shared-memory byte budget passed through PROJECTMESH_SHARED_MEMORY_BYTES.",
    )
    parser.add_argument(
        "--pipeline-depth",
        type=int,
        default=DEFAULT_PIPELINE_DEPTH,
        help="Worker-pool pipeline depth.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    mesh = resolve_mesh(root, args.mesh)

    output_root = args.output_root
    if output_root is None:
        output_root = (
            root
            / "output"
            / "shared_memory_style_opt"
            / f"{safe_stem(mesh)}_t{args.target_cells_per_block}"
        )
    elif not output_root.is_absolute():
        output_root = root / output_root

    env = os.environ.copy()
    env["PROJECTMESH_COMPRESSED_SHARED_MEMORY_SUBDIV"] = "1"
    env["PROJECTMESH_TRACE_SHARED_MEMORY_SUBDIV"] = "1"
    env["PROJECTMESH_STREAMING_WORKER_POOL"] = "1"
    env["PROJECTMESH_SUBDIV_PIPELINE_DEPTH"] = str(args.pipeline_depth)
    env["PROJECTMESH_SHARED_MEMORY_BYTES"] = str(args.shared_memory_bytes)
    env.pop("PROJECTMESH_STRICT_COMPRESSED_SHARED_MEMORY_SUBDIV", None)
    env.pop("PROJECTMESH_CUDA_GRAPH_SUBDIV", None)
    env.pop("PROJECTMESH_CUDA_GRAPH_MIN_CELLS", None)

    cmd = [
        sys.executable,
        str(root / "test" / "run_full_pipeline.py"),
        str(mesh),
        "--device",
        "gpu",
        "--clusters",
        "auto",
        "--target-cells-per-block",
        str(args.target_cells_per_block),
        "--single-block-max-cells",
        "0",
        "--no-subdiv-output",
        "--output-root",
        str(output_root),
        "--config",
        args.config,
        "--compressed-shared-memory-subdiv",
        "--shared-memory-bytes",
        str(args.shared_memory_bytes),
    ]
    if args.skip_build:
        cmd.append("--skip-build")
    if args.build_dir:
        cmd += ["--build-dir", args.build_dir]

    print("Shared-memory-style optimal run")
    print(f"  mesh: {mesh}")
    print(f"  output: {output_root}")
    print(f"  target cells/block: {args.target_cells_per_block}")
    print(f"  shared memory bytes: {args.shared_memory_bytes}")
    print(f"  worker pool depth: {args.pipeline_depth}")
    print("[run]", " ".join(str(part) for part in cmd))
    subprocess.run(cmd, cwd=root, check=True, env=env)

    summary_path = output_root / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    detail_path = Path(summary["detail"]) if summary.get("detail") else None
    detail = parse_detail(detail_path)
    timing = summary.get("timing_ms", {})
    wall = summary.get("wall_timing_ms", {})

    used = detail.get("compressed_shared_used")
    eligible = detail.get("compressed_shared_eligible")
    hit_rate = None
    if used is not None and eligible:
        hit_rate = 100.0 * float(used) / float(eligible)

    result = {
        "mesh": str(mesh),
        "output_root": str(output_root),
        "summary": str(summary_path),
        "detail": str(detail_path) if detail_path else None,
        "target_cells_per_block": args.target_cells_per_block,
        "shared_memory_bytes": args.shared_memory_bytes,
        "pipeline_depth": args.pipeline_depth,
        "subdivide_mesh_ms": timing.get("subdivide mesh"),
        "user_compute_wall_ms": wall.get("user compute"),
        "compressed_shared_hit_rate_percent": hit_rate,
    }
    result.update(detail)

    result_path = output_root / "shared_memory_style_result.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("Result")
    print(f"  subdivide mesh: {result['subdivide_mesh_ms']} ms")
    print(f"  user compute wall: {result['user_compute_wall_ms']} ms")
    print(f"  processed blocks: {result.get('processed_blocks')}")
    print(f"  compressed shared used/fallback: {used}/{detail.get('compressed_shared_fallback')}")
    if hit_rate is not None:
        print(f"  compressed shared hit rate: {hit_rate:.2f}%")
    print(f"  result json: {result_path}")


if __name__ == "__main__":
    main()
