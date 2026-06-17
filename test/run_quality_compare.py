import argparse
import json
import re
import subprocess
import time
from pathlib import Path


METRIC_ALIASES = {
    "Scaled Jacobian": "scaled_jacobian",
    "Aspect Ratio": "aspect_ratio",
    "Skewness": "skewness",
}


def run_command(cmd, cwd, capture=False):
    print("[run]", " ".join(str(x) for x in cmd), flush=True)
    if capture:
        result = subprocess.run(
            cmd,
            cwd=cwd,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        print(result.stdout, end="")
        return result.stdout
    subprocess.run(cmd, cwd=cwd, check=True)
    return ""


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


def test_executable(build_dir, config):
    candidates = [
        build_dir / config / "meshblock_test.exe",
        build_dir / "meshblock_test.exe",
        build_dir / "Release" / "meshblock_test.exe",
        build_dir / "Debug" / "meshblock_test.exe",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def configure_command(build_dir, device):
    cmd = [
        "cmake",
        "-S",
        ".",
        "-B",
        str(build_dir),
        "-DPROJECTMESH_BUILD_VIEWER=OFF",
    ]
    if device == "gpu":
        cmd += [
            "-DPROJECTMESH_ENABLE_CUDA=ON",
            "-DCUDAToolkit_ROOT=D:/CUDA",
            "-DCMAKE_CUDA_ARCHITECTURES=86",
        ]
        if Path("D:/CUDA").exists():
            cmd += ["-T", "cuda=D:\\CUDA"]
    else:
        cmd += ["-DPROJECTMESH_ENABLE_CUDA=OFF"]
    return cmd


def parse_quality_compare(output):
    metrics = {}
    current = None
    for line in output.splitlines():
        stripped = line.strip()
        if stripped in METRIC_ALIASES:
            current = METRIC_ALIASES[stripped]
            metrics[current] = {}
            continue

        if current is None:
            continue

        global_match = re.match(
            r"global:\s+([0-9.eE+-]+)\s+ms,\s+min\s+([^,]+),\s+mean\s+([^,]+),\s+max\s+([^,]+),\s+inverted\s+(\d+),\s+degenerate\s+(\d+)",
            stripped,
        )
        if global_match:
            metrics[current]["direct"] = {
                "total_ms": float(global_match.group(1)),
                "min": float(global_match.group(2)),
                "mean": float(global_match.group(3)),
                "max": float(global_match.group(4)),
                "inverted": int(global_match.group(5)),
                "degenerate": int(global_match.group(6)),
            }
            continue

        blocked_match = re.match(
            r"blocked:\s+([0-9.eE+-]+)\s+ms,\s+min\s+([^,]+),\s+mean\s+([^,]+),\s+max\s+([^,]+),\s+inverted\s+(\d+),\s+degenerate\s+(\d+)",
            stripped,
        )
        if blocked_match:
            metrics[current]["blocked"] = {
                "total_ms": float(blocked_match.group(1)),
                "min": float(blocked_match.group(2)),
                "mean": float(blocked_match.group(3)),
                "max": float(blocked_match.group(4)),
                "inverted": int(blocked_match.group(5)),
                "degenerate": int(blocked_match.group(6)),
            }
            continue

        detail_match = re.match(
            r"blocked detail:\s+blocks\s+(\d+),\s+build raw\s+([0-9.eE+-]+)\s+ms,\s+compute\s+([0-9.eE+-]+)\s+ms,\s+scatter\s+([0-9.eE+-]+)\s+ms",
            stripped,
        )
        if detail_match:
            metrics[current].setdefault("blocked", {}).update(
                {
                    "blocks": int(detail_match.group(1)),
                    "build_raw_ms": float(detail_match.group(2)),
                    "compute_ms": float(detail_match.group(3)),
                    "scatter_ms": float(detail_match.group(4)),
                }
            )
            continue

        diff_match = re.match(
            r"max raw diff:\s+([0-9.eE+-]+),\s+max display diff:\s+([0-9.eE+-]+)",
            stripped,
        )
        if diff_match:
            metrics[current]["max_raw_diff"] = float(diff_match.group(1))
            metrics[current]["max_display_diff"] = float(diff_match.group(2))

    return metrics


def average_runs(runs):
    if not runs:
        return {}

    averaged = {}
    for metric in METRIC_ALIASES.values():
        metric_runs = [run["metrics"][metric] for run in runs if metric in run["metrics"]]
        if not metric_runs:
            continue
        averaged[metric] = {}
        for path in ("direct", "blocked"):
            path_runs = [item[path] for item in metric_runs if path in item]
            if not path_runs:
                continue
            averaged[metric][path] = {}
            for key, value in path_runs[0].items():
                if isinstance(value, (int, float)):
                    averaged[metric][path][key] = sum(item[key] for item in path_runs) / len(path_runs)
        averaged[metric]["max_raw_diff"] = max(item.get("max_raw_diff", 0.0) for item in metric_runs)
        averaged[metric]["max_display_diff"] = max(item.get("max_display_diff", 0.0) for item in metric_runs)
    return averaged


def main():
    parser = argparse.ArgumentParser(
        description="Measure direct and blocked quality timings for all hex quality metrics."
    )
    parser.add_argument("mesh", help="Input .mesh file. Bare names resolve under input/.")
    parser.add_argument(
        "--device",
        choices=["cpu", "gpu"],
        default="gpu",
        help="Quality backend to use. GPU accelerates Scaled Jacobian when CUDA is enabled.",
    )
    parser.add_argument(
        "--clusters",
        default="32",
        help="Cluster count for the blocked path. Use auto for ClusteringParams auto mode.",
    )
    parser.add_argument(
        "--target-cells-per-block",
        default="200000",
        help="Auto-mode target core cells per block.",
    )
    parser.add_argument(
        "--single-block-max-cells",
        default="0",
        help="Auto-mode single-block threshold. Default 0 forces blocking when clusters=auto.",
    )
    parser.add_argument("--repeat", type=int, default=1, help="Number of measured runs.")
    parser.add_argument(
        "--build-dir",
        default=None,
        help="CMake build directory. Defaults to build_cuda for gpu and build_cpu for cpu.",
    )
    parser.add_argument("--config", default="Release", help="CMake config for multi-config generators.")
    parser.add_argument("--skip-build", action="store_true", help="Skip CMake configure/build.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for quality_compare.log and summary.json. Defaults under output/<mesh_stem>/quality_compare.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    mesh_path = resolve_mesh_path(root, args.mesh)
    build_dir = root / (args.build_dir or ("build_cuda" if args.device == "gpu" else "build_cpu"))
    output_dir = Path(args.output_dir) if args.output_dir else root / "output" / mesh_path.stem / "quality_compare"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_build:
        run_command(configure_command(build_dir, args.device), cwd=root)
        run_command(
            [
                "cmake",
                "--build",
                str(build_dir),
                "--config",
                args.config,
                "--target",
                "meshblock_test",
            ],
            cwd=root,
        )

    exe = test_executable(build_dir, args.config)
    if not exe.exists():
        raise SystemExit(f"meshblock_test executable not found: {exe}")

    runs = []
    log_path = output_dir / "quality_compare.log"
    with log_path.open("w", encoding="utf-8") as log:
        for run_index in range(args.repeat):
            print(f"[quality] run {run_index + 1}/{args.repeat}", flush=True)
            cmd = [
                str(exe),
                str(mesh_path),
                str(output_dir / "source.mesh"),
                str(output_dir / "blocks"),
                args.clusters,
                "--quality-compare",
                "--quality-device",
                args.device,
                "--target-cells-per-block",
                args.target_cells_per_block,
                "--single-block-max-cells",
                args.single_block_max_cells,
            ]
            begin = time.perf_counter()
            output = run_command(cmd, cwd=root, capture=True)
            wall_ms = (time.perf_counter() - begin) * 1000.0
            log.write(f"===== run {run_index + 1} wall_ms={wall_ms:.3f} =====\n")
            log.write(output)
            log.write("\n")
            runs.append(
                {
                    "run": run_index + 1,
                    "wall_ms": wall_ms,
                    "metrics": parse_quality_compare(output),
                }
            )

    summary = {
        "mesh": str(mesh_path),
        "device": args.device,
        "clusters": args.clusters,
        "target_cells_per_block": int(args.target_cells_per_block),
        "single_block_max_cells": int(args.single_block_max_cells),
        "repeat": args.repeat,
        "runs": runs,
        "average": average_runs(runs),
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nQuality timing summary")
    for metric, values in summary["average"].items():
        direct = values.get("direct", {})
        blocked = values.get("blocked", {})
        print(
            f"  {metric}: direct {direct.get('total_ms', 0.0):.3f} ms, "
            f"blocked {blocked.get('total_ms', 0.0):.3f} ms "
            f"({blocked.get('blocks', 0):.0f} blocks)"
        )
    print(f"  log: {log_path}")
    print(f"  summary: {summary_path}")


if __name__ == "__main__":
    main()
