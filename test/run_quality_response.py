"""Replay the same viewer workload in synchronous and asynchronous modes."""
import argparse
import csv
import datetime
import math
from pathlib import Path
import statistics
import subprocess

from run_viewer import resolve_mesh_path
from run_full_pipeline import timed_run_command_with_memory

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("mode id action metric cells cached queue_ms compute_ms stats_ms "
          "submit_ms present_ms longest_frame_ms mean low_count new_regions "
          "prepare_ms threshold visible_cells visible_faces commit_ms").split()
GL_FIELDS = "gl_source_ms gl_upload_ms gl_compute_ms gl_draw_ms".split()
CHECK = "id action metric cells cached threshold mean low_count new_regions visible_cells visible_faces".split()


def replay(exe, mesh, directory, trial, mode, args):
    subdivision, filters = args.subdivide, args.filters
    flag = "--quality-benchmark-subdivision" if subdivision else "--quality-benchmark"
    cmd = [str(exe), str(mesh), flag]
    if subdivision:
        cmd.append(str(directory / "child.mesh"))
    if filters:
        cmd.append("--quality-filters")
    if args.profile:
        cmd.append("--quality-gl-profile")
    if mode == "sync":
        cmd.append("--quality-sync")
    log = directory / f"{trial}_{mode}.log"
    if args.profile:
        try:
            output, wall_ms, memory = timed_run_command_with_memory(
                cmd, ROOT, capture=True, echo=False, print_captured=False,
                sample_interval_s=0.1, timeout_s=600)
        except subprocess.CalledProcessError as error:
            log.write_text(error.output or "", encoding="utf-8")
            raise
        log.write_text(output, encoding="utf-8")
        record = dict(trial=trial, mode=mode, process_wall_ms=wall_ms, **memory)
        path = directory / "resources.csv"
        with path.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, list(record))
            if not stream.tell():
                writer.writeheader()
            writer.writerow(record)
    else:
        with log.open("wb") as stream:
            subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                           timeout=600, check=True)
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    rows = []
    traces = {}
    for line in lines:
        if line.startswith("QUALITY_GL,"):
            _, step, *values = line.split(",")
            if len(values) != len(GL_FIELDS) or step in traces:
                raise ValueError(f"Invalid GL trace in {log}")
            traces[step] = dict(zip(GL_FIELDS, values))
        if line.startswith("QUALITY,"):
            values = line.split(",")[1:]
            if len(values) != len(FIELDS) or values[:2] != [mode, str(len(rows) + 1)]:
                raise ValueError(f"Unexpected record in {log}: {line}")
            rows.append(dict(zip(FIELDS, values), trial=trial))
    if args.profile:
        if set(traces) != {row["id"] for row in rows}:
            raise ValueError(f"Incomplete GPU timestamps in {log}")
        for row in rows:
            row.update(traces[row["id"]])
    expected = [("color", "1", "0"), ("color", "1", "1"), ("color", "3", "0"),
                ("histogram", "3", "1")]
    if subdivision:
        expected.extend([("compare", "1", "0"), ("compare", "1", "1")])
    if filters:
        expected.extend([("filter", "3", "1")] * 3)
    if [(r["action"], r["metric"], r["cached"]) for r in rows] != expected:
        raise ValueError(f"Incomplete replay in {log}")
    if filters:
        first, loose, strict = rows[-3:]
        if (first["visible_cells"] != rows[3]["low_count"] or
                not int(loose["visible_cells"]) >= int(first["visible_cells"]) >= int(strict["visible_cells"])):
            raise ValueError(f"GPU filter counts disagree with the histogram or threshold order in {log}")
    return rows


def summarize(rows):
    for step in sorted({r["id"] for r in rows}):
        group = [r for r in rows if r["id"] == step]
        if len({tuple(r[k] for k in CHECK) for r in group}) != 1:
            raise ValueError(f"Different results or cache states at step {step}. Inspect raw.csv")
        for field in ("longest_frame_ms", "present_ms"):
            summary = {key: group[0][key] for key in CHECK[:6]}
            summary["measure"] = field
            for mode in ("sync", "async"):
                samples = sorted(float(r[field]) for r in group if r["mode"] == mode)
                summary[mode + "_median"] = statistics.median(samples)
                summary[mode + "_p95"] = samples[math.ceil(0.95 * len(samples)) - 1]
                summary[mode + "_max"] = samples[-1]
            summary["ratio"] = summary["sync_median"] / summary["async_median"]
            yield summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--filters", action="store_true",
                        help="Also replay first and subsequent quality filters (requires clipping resources).")
    parser.add_argument("--profile", action="store_true",
                        help="Record OpenGL timestamps and process memory samples in a separate profiling run.")
    parser.add_argument("--subdivide", action="store_true",
                        help="Subdivide once before replay and include parent-child comparisons.")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    mesh = resolve_mesh_path(ROOT, args.mesh).resolve()
    exe = ROOT / "build/Release/meshblock_viewer.exe"
    if not exe.exists():
        parser.error(f"Build {exe} first")
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    directory = ROOT / "output/quality_response" / f"{mesh.stem}_{stamp}"
    directory.mkdir(parents=True)
    print(directory, flush=True)
    (directory / "settings.txt").write_text(
        f"mesh={mesh}\nexe={exe}\nrepeat={args.repeat}\nsubdivide={args.subdivide}\n"
        f"filters={args.filters}\nprofile={args.profile}\n", encoding="utf-8")
    if args.subdivide:
        # Reuse one exported child across modes and trials to keep threshold classifications fixed.
        cli = exe.with_name("meshblock_test.exe")
        cmd = [str(cli), str(mesh), "source.mesh", "blocks", "32", "--subdivide",
               "--subdivide-output", "child.mesh"]
        with (directory / "prepare.log").open("wb") as log:
            subprocess.run(cmd, cwd=directory, stdout=log, stderr=subprocess.STDOUT, check=True)
    rows = []
    with (directory / "raw.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ["trial"] + FIELDS + GL_FIELDS)
        writer.writeheader()
        for trial in range(1, args.repeat + 1):
            modes = ("sync", "async") if trial % 2 else ("async", "sync")
            for mode in modes:
                batch = replay(exe, mesh, directory, trial, mode, args)
                writer.writerows(batch)
                stream.flush()
                rows.extend(batch)
    results = list(summarize(rows))
    with (directory / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    for r in results:
        print(f"{r['id']} {r['action']:10} {r['measure']:17} "
              f"{r['sync_median']:8.3f} / {r['async_median']:8.3f} = {r['ratio']:.3f}x")


if __name__ == "__main__":
    main()
