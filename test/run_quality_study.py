"""Paired quality analysis for one subdivision and two independent smoothing runs."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from run_mesh_validation import environment_info, resolve_mesh_path

METRICS = ("scaled_jacobian", "aspect_ratio", "skewness")
CORNERS = ((1, 3, 4), (2, 0, 5), (3, 1, 6), (0, 2, 7),
           (7, 5, 0), (4, 6, 1), (5, 7, 2), (6, 4, 3))


def cpu_reference(points):
    """Independent float64 reference on the same float32 input coordinates."""
    sj, skew, shortest, longest = np.ones(len(points)), np.zeros(len(points)), np.inf, 0
    for i, neighbors in enumerate(CORNERS):
        edges = points[:, neighbors] - points[:, i:i+1]
        lengths = np.linalg.norm(edges, axis=2)
        shortest = np.minimum(shortest, lengths.min(axis=1))
        longest = np.maximum(longest, lengths.max(axis=1))
        denom = lengths.prod(axis=1)
        det = np.linalg.det(edges)
        sj = np.minimum(sj, np.divide(det, denom, out=np.zeros_like(det), where=denom > 1e-14))
        for a, b in ((0, 1), (1, 2), (2, 0)):
            denom = lengths[:, a] * lengths[:, b]
            dot = (edges[:, a] * edges[:, b]).sum(axis=1)
            skew = np.maximum(skew, abs(np.divide(dot, denom, out=np.ones_like(dot), where=denom > 1e-14)))
    aspect = np.divide(longest, shortest, out=np.full_like(longest, np.inf), where=shortest > 1e-14)
    return sj.clip(-1, 1), aspect, skew.clip(0, 1)


def read_snapshot(path):
    with path.open("rb") as f:
        def read(dtype, n):
            data = np.fromfile(f, dtype, int(n))
            if len(data) != n:
                raise ValueError(f"Incomplete snapshot {path}")
            return data

        v, n = map(int, read("<u8", 2))
        if not v or not n:
            raise ValueError("Empty mesh")
        xyz = read("<f4", 3*v).reshape(-1, 3)
        cells = read("<u4", 8*n).reshape(-1, 8)
        results = [(read("<f8", 1)[0], read("<u4", 1)[0], read("<f4", n)) for _ in METRICS]
        if f.read(1) or cells.max() >= v or not np.isfinite(xyz).all():
            raise ValueError(f"Invalid snapshot {path}")
        return xyz, cells, results


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def analyze(folder, output, args):
    stats, pairs, values, hist = [], [], {}, []
    base = "input" if args.smooth_input else "child"
    failed = False
    with (output / "new_low.csv").open("w", newline="", encoding="utf-8-sig") as f:
        locations = csv.writer(f)
        locations.writerow(["stage", "metric", "before_id", "after_id", "before", "after", "x", "y", "z"])
        for stage in ("input", "child", "laplacian", "cae"):
            xyz, cells, results = read_snapshot(folder / (stage + ".bin"))
            if stage == base:
                baseline_cells = cells
            if stage in ("laplacian", "cae") and not np.array_equal(cells, baseline_cells):
                raise ValueError("Connectivity changed during smoothing")
            n = len(cells)
            errors = np.zeros(3)
            mismatches = np.zeros(3, dtype=int)
            start = time.perf_counter()
            for i in range(0, n, 32768):
                chunk = cells[i:i+32768]
                for j, ref in enumerate(cpu_reference(xyz[chunk].astype(float))):
                    gpu = results[j][2][i:i+len(chunk)]
                    finite = np.isfinite(ref) & np.isfinite(gpu)
                    errors[j] = max(errors[j], abs(gpu[finite] - ref[finite]).max(initial=0))
                    mismatches[j] += (~np.isclose(gpu, ref, atol=1e-6, rtol=1e-5)).sum()
            print(stage, n, "cells, CPU reference + checks (s)", round(time.perf_counter()-start, 3))
            failed |= bool(mismatches.any())
            if stage in ("input", "child"):
                values[stage] = [r[2] for r in results]
            for j, (ms, degenerate, q) in enumerate(results):
                threshold = np.float32(args.thresholds[j])
                sign = 1 if j == 0 else -1
                low = sign*q < sign*threshold
                finite = q[np.isfinite(q)]
                # Fixed edges allow comparison across operations and meshes. Include the AR overflow bin.
                bins = (np.linspace(-1, 1, 41), np.r_[np.linspace(1, 6, 51), np.inf], np.linspace(0, 1, 21))[j]
                counts, _ = np.histogram(q, bins)
                if counts.sum() != n:
                    raise ValueError(f"Out-of-range values in {stage} {METRICS[j]}")
                for left, right, count in zip(bins, bins[1:], counts):
                    hist.append(dict(stage=stage, metric=METRICS[j], left=left, right=right,
                                     count=count, fraction=count/n))
                stats.append(dict(stage=stage, metric=METRICS[j], threshold=threshold, cells=n,
                                  low=low.sum(), low_fraction=low.mean(), degenerate=degenerate,
                                  inverted=(q < 0).sum() if j == 0 else None, nonfinite=n-len(finite),
                                  minimum=q.min(), maximum=q.max(), finite_mean=finite.mean(dtype=float) if len(finite) else None,
                                  cuda_call_ms=ms, cpu_gpu_max_abs_finite=errors[j], cpu_gpu_mismatches=mismatches[j]))
                if stage == "input":
                    continue
                before = "input" if stage == "child" else base
                old = values[before][j]
                width = 8 if stage == "child" else 1
                if n != width*len(old):
                    raise ValueError("Unexpected number of output cells")
                bad_count = low.reshape(-1, width).sum(axis=1)
                eligible = sign*old >= sign*threshold
                new = eligible & (bad_count > 0)
                worst = (np.min if sign == 1 else np.max)(q.reshape(-1, width), axis=1)
                valid = np.isfinite(old) & np.isfinite(worst)
                delta = sign*(worst[valid].astype(float) - old[valid])
                improved = (delta > args.epsilon).sum()
                worse = (delta < -args.epsilon).sum()
                pairs.append(dict(before=before, after=stage, metric=METRICS[j], threshold=threshold,
                                  regions=len(old), eligible=eligible.sum(), affected=(bad_count > 0).sum(),
                                  newly_affected=new.sum(), r_new=new.sum()/eligible.sum() if eligible.any() else None,
                                  finite_pairs=len(delta), improved=improved, worsened=worse,
                                  unchanged=len(delta)-improved-worse, mean_delta=delta.mean() if len(delta) else None,
                                  **{f"bad_{k}": count for k, count in enumerate(np.bincount(bad_count, minlength=9))}))
                for cell in np.flatnonzero(low):
                    region = cell // width
                    if new[region]:
                        center = xyz[cells[cell]].mean(axis=0, dtype=float)
                        locations.writerow([stage, METRICS[j], region, cell, old[region], q[cell], *center])
    write_table(output / "histogram.csv", hist)
    write_table(output / "metrics.csv", stats)
    write_table(output / "comparisons.csv", pairs)
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh")
    parser.add_argument("--clusters", default="auto")
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--step", type=float, default=0.5)
    parser.add_argument("--move-boundary", action="store_true")
    parser.add_argument("--smooth-input", action="store_true")
    parser.add_argument("--thresholds", type=float, nargs=3, default=[0.5, 3, 0.5])
    parser.add_argument("--epsilon", type=float, default=1e-6)
    parser.add_argument("--output-dir", type=Path, default=Path("output/quality_study"))
    parser.add_argument("--exe", type=Path, default=Path("build/Release/meshblock_test.exe"))
    args = parser.parse_args()
    if args.clusters != "auto" and (not args.clusters.isdecimal() or int(args.clusters) < 1):
        parser.error("Invalid block count")
    if not (0 < args.step <= 1 and args.iterations >= 1 and args.epsilon >= 0
            and np.isfinite([*args.thresholds, args.epsilon]).all()):
        parser.error("Invalid parameters")
    root = Path(__file__).resolve().parents[1]
    mesh = resolve_mesh_path(root, args.mesh).resolve()
    if not args.exe.is_file():
        parser.error("Build meshblock_test first or specify --exe")
    output = args.output_dir.resolve() / (mesh.stem + datetime.now().strftime("_%Y%m%d_%H%M%S_%f"))
    output.mkdir(parents=True)
    command = [str(args.exe.resolve()), str(mesh), "unused", "blocks", args.clusters, "--study-snapshots",
               "--smooth-iterations", str(args.iterations), "--smooth-lambda", str(args.step)]
    if args.smooth_input:
        command.append("--smooth-input")
    if args.move_boundary:
        command.append("--smooth-move-boundary")
    (output / "settings.json").write_text(json.dumps(dict(command=command, settings=vars(args),
        environment=environment_info(root)), indent=2, default=str, ensure_ascii=False), encoding="utf8")
    print(output, flush=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        with (output / "run.log").open("wb") as log:
            subprocess.run(command, cwd=tmp, stdout=log, stderr=subprocess.STDOUT, check=True)
        if analyze(Path(tmp), output, args):
            raise SystemExit("CPU/CUDA mismatch. Inspect metrics.csv")


if __name__ == "__main__":
    main()
