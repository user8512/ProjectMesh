import argparse
import json
import subprocess
import sys
from pathlib import Path


def resolve_mesh_path(root, mesh_arg):
    path = Path(mesh_arg)
    candidates = []
    if path.suffix:
        candidates.append(path)
        if not path.is_absolute():
            candidates.append(root / path)
            candidates.append(root / "input" / path)
    else:
        candidates.append(path.with_suffix(".mesh"))
        if not path.is_absolute():
            candidates.append(root / path.with_suffix(".mesh"))
            candidates.append(root / "input" / path.with_suffix(".mesh"))
            candidates.append(root / "input" / path)

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise SystemExit(f"Input mesh not found: {mesh_arg}")


def run_command(cmd, cwd):
    print("[run]", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def format_ms(value):
    if value is None:
        return "-"
    return f"{float(value):.3f}"


def format_ratio(value):
    if value is None:
        return "-"
    return f"{float(value):.4f}"


def parse_detail_value(detail_path, key):
    if not detail_path or not detail_path.is_file():
        return None
    prefix = f"{key}:"
    for line in detail_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = line.strip()
        if not stripped.startswith(prefix):
            continue
        value = stripped[len(prefix):].strip().split()
        if not value:
            return None
        try:
            return float(value[0])
        except ValueError:
            return None
    return None


def print_results(results):
    labels = [
        ("kmeans", "k-means"),
        ("aabb", "AABB"),
    ]
    cluster_counts = sorted({item["clusters"] for item in results})
    for clusters in cluster_counts:
        parts = []
        for method, label in labels:
            item = next(
                (
                    candidate
                    for candidate in results
                    if candidate["clusters"] == clusters and candidate["method"] == method
                ),
                {},
            )
            parts.append(
                f"{label}:{format_ms(item.get('cluster_ms'))}ms,"
                f"ribbon={format_ratio(item.get('mean_block_ribbon_ratio'))}"
            )
        print(f"{clusters}blocks:" + ",".join(parts))


def print_results_table(results, kmeans_iterations):
    headers = ["k", "method", "cluster_ms", "mean_block_ribbon_ratio"]
    rows = []
    for item in results:
        rows.append([
            str(item["clusters"]),
            item["method"],
            format_ms(item.get("cluster_ms")),
            format_ratio(item.get("mean_block_ribbon_ratio")),
        ])

    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows))
        for i in range(len(headers))
    ]
    print()
    print("Clustering Comparison")
    print(f"  KMeans iterations: {kmeans_iterations}")
    print("  mean_block_ribbon_ratio is the average over blocks of ribbon / (core + ribbon)")
    print()
    print("  " + "  ".join(headers[i].ljust(widths[i]) for i in range(len(headers))))
    print("  " + "  ".join("-" * widths[i] for i in range(len(headers))))
    for row in rows:
        print("  " + "  ".join(row[i].ljust(widths[i]) for i in range(len(row))))


def main():
    parser = argparse.ArgumentParser(
        description="Compare AABB and KMeans raw-block clustering for one mesh."
    )
    parser.add_argument(
        "mesh",
        help="Input mesh stem or path. Example: bunny_subdiv_2 resolves to input/bunny_subdiv_2.mesh.",
    )
    parser.add_argument(
        "-k",
        "--clusters",
        type=int,
        default=None,
        help="Optional single cluster count. Defaults to testing 8, 16, 32, and 64.",
    )
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--config", default="Release")
    parser.add_argument("--build-dir", default=None)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--keep-output", action="store_true")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--target-cells-per-block", type=int, default=200000)
    parser.add_argument("--single-block-max-cells", type=int, default=2000000)
    parser.add_argument("--kmeans-iterations", type=int, default=10)
    args = parser.parse_args()
    if args.clusters is not None and args.clusters < 1:
        raise SystemExit("--clusters must be >= 1")

    root = Path(__file__).resolve().parents[1]
    mesh_path = resolve_mesh_path(root, args.mesh)
    output_suffix = f"{args.clusters}blocks" if args.clusters is not None else "multi_k"
    output_root = Path(args.output_root) if args.output_root else root / "output" / f"{mesh_path.stem}_{output_suffix}_cluster_compare"
    if not output_root.is_absolute():
        output_root = root / output_root
    output_root.mkdir(parents=True, exist_ok=True)

    pipeline = root / "test" / "run_full_pipeline.py"
    block_counts = [args.clusters] if args.clusters is not None else [8, 16, 32, 64]
    methods = ["aabb", "kmeans"]
    results = []
    first_run = True

    for blocks in block_counts:
        for method in methods:
            case_output = output_root / f"{blocks}blocks_{method}"
            cmd = [
                sys.executable,
                str(pipeline),
                str(mesh_path),
                "-k",
                str(blocks),
                "--device",
                args.device,
                "--config",
                args.config,
                "--no-profile-subdiv",
                "--cluster-only",
                "--clustering-method",
                method,
                "--kmeans-iterations",
                str(args.kmeans_iterations),
                "--target-cells-per-block",
                str(args.target_cells_per_block),
                "--single-block-max-cells",
                str(args.single_block_max_cells),
                "--output-root",
                str(case_output),
            ]
            if args.build_dir:
                cmd += ["--build-dir", args.build_dir]
            if args.keep_output:
                cmd += ["--keep-output"]
            if args.skip_build or not first_run:
                cmd += ["--skip-build"]

            run_command(cmd, cwd=root)
            first_run = False

            summary_path = case_output / "summary.json"
            if not summary_path.exists():
                raise SystemExit(f"Expected summary not found: {summary_path}")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            timings = summary.get("timing_ms", {})
            detail = summary.get("detail")
            detail_path = Path(detail) if detail else None
            results.append({
                "clusters": blocks,
                "method": method,
                "cluster_ms": timings.get("cluster only"),
                "mean_block_ribbon_ratio": parse_detail_value(
                    detail_path,
                    "mean block ribbon ratio",
                ),
            })

    print_results_table(results, args.kmeans_iterations)
    print_results(results)


if __name__ == "__main__":
    main()
