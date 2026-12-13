"""比较同一次细分后，Laplacian 平滑和 CAE 优化对逐单元质量的影响。"""

import argparse
import csv
from datetime import datetime
import math
from pathlib import Path
import subprocess

from run_full_pipeline import configure_command, executable_path
from run_quality_compare import resolve_mesh_path


METRICS = {
    "scaled_jacobian": (0.5, True),
    "aspect_ratio": (3.0, False),
    "skewness": (0.5, False),
}
CASES = ("subdivision", "laplacian", "cae")


def classify(value, threshold, lower_is_worse):
    if math.isnan(value):
        return None
    return value < threshold if lower_is_worse else value > threshold


def summarize(metric, case, values, baseline, counts, operation_ms):
    threshold, lower_is_worse = METRICS[metric]
    size, inverted, degenerate = counts
    ordered = sorted(value for value in values if not math.isnan(value))
    quantile = 0.05 if lower_is_worse else 0.95
    tail = ordered[math.ceil(quantile * len(ordered)) - 1] if ordered else ""
    worst = (ordered[0] if lower_is_worse else ordered[-1]) if ordered else ""
    statuses = [classify(value, threshold, lower_is_worse) for value in values]
    before_statuses = [classify(value, threshold, lower_is_worse) for value in baseline]
    sign = -1 if lower_is_worse else 1
    differences = [
        sign * (after - before)
        for before, after in zip(baseline, values, strict=True)
        if math.isfinite(before) and math.isfinite(after)
    ]
    tolerance = 1e-6
    improved = sum(delta < -tolerance for delta in differences)
    worsened = sum(delta > tolerance for delta in differences)
    return {
        "case": case,
        "metric": metric,
        "cells": size,
        "threshold": threshold,
        "low_quality": statuses.count(True),
        "low_quality_pct": 100 * statuses.count(True) / size,
        "unknown_quality": statuses.count(None),
        "tail_percentile": int(quantile * 100),
        "tail_value": tail,
        "worst_value": worst,
        "inverted": inverted,
        "degenerate": degenerate,
        "recovered": sum(a is True and b is False for a, b in zip(before_statuses, statuses)),
        "new_low_quality": sum(a is False and b is True for a, b in zip(before_statuses, statuses)),
        "improved": improved,
        "unchanged": len(differences) - improved - worsened,
        "worsened": worsened,
        "nonfinite_pairs": size - len(differences),
        "operation_ms": operation_ms,
    }


def parse_output(output):
    counts = {metric: [] for metric in METRICS}
    paired = {metric: [] for metric in METRICS}
    timing = []
    for line in output.splitlines():
        kind, *fields = line.split("\t")
        if kind == "pilot_timing":
            timing = list(map(float, fields))
        elif kind == "pilot_counts":
            metric, *numbers = fields
            counts[metric].append(tuple(map(int, numbers)))
        elif kind == "pilot_cell":
            metric, *values = fields
            paired[metric].append(tuple(map(float, values)))

    if len(timing) != len(CASES):
        raise ValueError("缺少三组操作的计时")
    for metric, rows in paired.items():
        if not rows or len(counts[metric]) != len(CASES) or any(
            count[0] != len(rows) for count in counts[metric]
        ):
            raise ValueError(f"逐单元结果数量不匹配：{metric}")
        values = list(zip(*rows, strict=True))
        for case, raw, count, elapsed in zip(CASES, values, counts[metric], timing, strict=True):
            yield summarize(metric, case, raw, values[0], count, elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meshes", nargs="*", default=["cow.mesh", "input/original/good-bracket_1.hh.sat.mesh"])
    parser.add_argument("--clusters", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--lambda", dest="step", type=float, default=0.5)
    parser.add_argument("--move-boundary", action="store_true")
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument("--config", default="Release")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.clusters < 1 or args.iterations < 1 or not 0 < args.step <= 1:
        parser.error("分块数和迭代次数至少为 1，lambda 须在 (0, 1] 内")

    root = Path(__file__).resolve().parents[1]
    meshes = [resolve_mesh_path(root, mesh).resolve() for mesh in args.meshes]
    build_dir = root / args.build_dir
    if not args.skip_build:
        subprocess.run(configure_command(build_dir), cwd=root, check=True)
        subprocess.run(
            ["cmake", "--build", build_dir, "--config", args.config, "--target", "meshblock_test"],
            cwd=root, check=True,
        )
    executable = executable_path(build_dir, args.config)
    output_dir = args.output_dir or (
        root / "output" / "post_subdivision_quality_pilot" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for index, mesh in enumerate(meshes, 1):
        command = [
            str(executable), str(mesh), "--post-subdivision-quality-pilot",
            "--clusters", str(args.clusters), "--smooth-iterations", str(args.iterations),
            "--smooth-lambda", str(args.step),
        ]
        if args.move_boundary:
            command.append("--smooth-move-boundary")
        print(f"运行 {mesh.name}，分块数 {args.clusters}，迭代 {args.iterations} 次", flush=True)
        process = subprocess.run(command, cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace")
        log = output_dir / f"{index:02d}_{mesh.stem}.log"
        log.write_text(subprocess.list2cmdline(command) + "\n" + process.stdout + process.stderr, encoding="utf-8")
        if process.returncode:
            raise SystemExit(f"实验失败，日志见 {log}")
        results.extend(
            {
                "mesh": str(mesh),
                "clusters": args.clusters,
                "iterations": args.iterations,
                "lambda": args.step,
                "move_boundary": args.move_boundary,
                **row,
            }
            for row in parse_output(process.stdout)
        )

    summary = output_dir / "summary.csv"
    with summary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(summary)


if __name__ == "__main__":
    main()
