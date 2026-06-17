import argparse
import json
import re
import time
from pathlib import Path

from run_full_pipeline import (
    clean_path,
    configure_command,
    empty_memory_metrics,
    executable_path,
    timed_run_command,
    timed_run_command_with_memory,
    user_compute_wall_ms,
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


def parse_quality_line(line):
    match = re.match(
        r"(?P<name>Scaled Jacobian|Aspect Ratio|Skewness):\s+"
        r"min\s+(?P<min>[-+0-9.eEinf]+),\s+"
        r"mean\s+(?P<mean>[-+0-9.eEinf]+),\s+"
        r"max\s+(?P<max>[-+0-9.eEinf]+),\s+"
        r"inverted\s+(?P<inverted>\d+),\s+"
        r"degenerate\s+(?P<degenerate>\d+)",
        line.strip(),
    )
    if not match:
        return None
    key = match.group("name").lower().replace(" ", "_")
    return key, {
        "min": float(match.group("min")),
        "mean": float(match.group("mean")),
        "max": float(match.group("max")),
        "inverted": int(match.group("inverted")),
        "degenerate": int(match.group("degenerate")),
    }


def parse_output(output):
    result = {
        "before": {},
        "after": {},
        "timing_ms": {},
        "mesh": {},
    }
    section = None
    for line in output.splitlines():
        stripped = line.strip()
        if stripped == "Quality before":
            section = "before"
            continue
        if stripped == "Quality after":
            section = "after"
            continue
        if stripped.startswith("source vertices:"):
            result["mesh"]["source_vertices"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("source cells:"):
            result["mesh"]["source_cells"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("optimized vertices:"):
            result["mesh"]["optimized_vertices"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("optimized cells:"):
            result["mesh"]["optimized_cells"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("quality before:") and " ms" in stripped:
            result["timing_ms"]["quality_before"] = float(stripped.split(":", 1)[1].strip().split()[0])
        elif stripped.startswith("quality after:") and " ms" in stripped:
            result["timing_ms"]["quality_after"] = float(stripped.split(":", 1)[1].strip().split()[0])
        elif stripped.startswith("optimize mesh:") and " ms" in stripped:
            result["timing_ms"]["optimize_mesh"] = float(stripped.split(":", 1)[1].strip().split()[0])
        elif stripped.startswith("build boundary:") and " ms" in stripped:
            result["timing_ms"]["build_boundary"] = float(stripped.split(":", 1)[1].strip().split()[0])
        elif stripped.startswith("build block structures:") and " ms" in stripped:
            result["timing_ms"]["build_blocks"] = float(stripped.split(":", 1)[1].strip().split()[0])
        elif stripped.startswith("smooth vertices:") and " ms" in stripped:
            result["timing_ms"]["optimize_vertices"] = float(stripped.split(":", 1)[1].strip().split()[0])
        elif stripped.startswith("merge blocks:") and " ms" in stripped:
            result["timing_ms"]["merge_blocks"] = float(stripped.split(":", 1)[1].strip().split()[0])

        parsed = parse_quality_line(stripped)
        if parsed is not None and section in ("before", "after"):
            key, value = parsed
            result[section][key] = value

    deltas = {}
    for key, before in result["before"].items():
        after = result["after"].get(key)
        if not after:
            continue
        deltas[key] = {
            "min": after["min"] - before["min"],
            "mean": after["mean"] - before["mean"],
            "max": after["max"] - before["max"],
            "inverted": after["inverted"] - before["inverted"],
            "degenerate": after["degenerate"] - before["degenerate"],
        }
    result["delta"] = deltas
    return result


def print_summary(parsed, log_path):
    mesh = parsed["mesh"]
    print("Mesh")
    if "source_vertices" in mesh:
        print(f"  vertices: {mesh['source_vertices']}")
    if "source_cells" in mesh:
        print(f"  cells: {mesh['source_cells']}")
    print("Quality Delta")
    for key in ("scaled_jacobian", "aspect_ratio", "skewness"):
        delta = parsed["delta"].get(key)
        after = parsed["after"].get(key)
        if not delta or not after:
            continue
        label = key.replace("_", " ").title()
        print(
            f"  {label}: min {delta['min']:+.6g}, mean {delta['mean']:+.6g}, "
            f"after min {after['min']:.6g}, after mean {after['mean']:.6g}, "
            f"inverted {after['inverted']}, degenerate {after['degenerate']}"
        )
    print("Timing")
    for key in ("optimize_mesh", "build_blocks", "optimize_vertices", "quality_before", "quality_after"):
        value = parsed["timing_ms"].get(key)
        if value is not None:
            print(f"  {key}: {value:.3f} ms")
    print(f"[detail] {log_path}")


def main():
    script_begin = time.perf_counter()
    parser = argparse.ArgumentParser(
        description="Run CAE_Optimize and quantify before/after quality changes."
    )
    parser.add_argument("mesh", help="Input .mesh file. Bare names resolve under input/.")
    parser.add_argument("--device", choices=["cpu", "gpu"], default="gpu", help="Build and quality backend.")
    parser.add_argument("--clusters", default="32", help="Cluster count for CAE optimization.")
    parser.add_argument("--target-cells-per-block", type=int, default=200000)
    parser.add_argument("--single-block-max-cells", type=int, default=0)
    parser.add_argument("--cae-iterations", type=int, default=1)
    parser.add_argument("--cae-lambda", type=float, default=0.5)
    parser.add_argument("--cae-move-boundary", action="store_true")
    parser.add_argument("--write-cae", action="store_true", help="Write after_cae_optimize.mesh.")
    parser.add_argument("--profile-memory", action="store_true")
    parser.add_argument("--memory-sample-interval", type=float, default=0.5)
    parser.add_argument("--build-dir", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--config", default="Release")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    mesh_path = resolve_mesh_path(root, args.mesh)
    build_dir = root / (args.build_dir or ("build_cuda" if args.device == "gpu" else "build_cpu"))
    output_root = (
        Path(args.output_root)
        if args.output_root
        else root / "output" / f"{mesh_path.stem}_cae_quality_compare"
    )
    if not output_root.is_absolute():
        output_root = root / output_root
    output_root.mkdir(parents=True, exist_ok=True)

    build_log = output_root / "build.log"
    log_path = output_root / "cae_quality_compare.log"
    summary_path = output_root / "summary.json"
    source_mesh = output_root / "source.mesh"
    blocks_dir = output_root / "blocks"
    optimized_mesh = output_root / "after_cae_optimize.mesh"
    for path in (build_log, log_path, summary_path, source_mesh, blocks_dir, optimized_mesh):
        clean_path(path)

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
        build_log.write_text(configure_output + build_output, encoding="utf-8")
    else:
        configure_wall_ms = None
        build_wall_ms = None

    exe = executable_path(build_dir, args.config)
    if not exe.exists():
        raise SystemExit(f"meshblock_test executable not found: {exe}")

    cmd = [
        str(exe),
        str(mesh_path),
        str(source_mesh),
        str(blocks_dir),
        str(args.clusters),
        "--target-cells-per-block",
        str(args.target_cells_per_block),
        "--single-block-max-cells",
        str(args.single_block_max_cells),
        "--cae-quality-compare",
        "--cae-iterations",
        str(args.cae_iterations),
        "--cae-lambda",
        str(args.cae_lambda),
        "--cae-output",
        str(optimized_mesh),
        "--quality-device",
        args.device,
    ]
    if args.write_cae:
        cmd += ["--cae-optimize"]
    else:
        cmd += ["--no-cae-output"]
    if args.cae_move_boundary:
        cmd += ["--cae-move-boundary"]

    if args.profile_memory:
        output, executable_wall_ms, memory = timed_run_command_with_memory(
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
        memory = empty_memory_metrics(False, args.memory_sample_interval)

    log_path.write_text(output, encoding="utf-8")
    parsed = parse_output(output)
    parsed["wall_timing_ms"] = {
        "script_total": (time.perf_counter() - script_begin) * 1000.0,
        "configure": configure_wall_ms,
        "build": build_wall_ms,
        "test_executable": executable_wall_ms,
        "user_compute": user_compute_wall_ms(executable_wall_ms, parsed["timing_ms"]),
    }
    parsed["input"] = str(mesh_path)
    parsed["command"] = [str(item) for item in cmd]
    parsed["memory"] = memory
    parsed["log"] = str(log_path)
    parsed["optimized_mesh"] = str(optimized_mesh) if args.write_cae else None
    summary_path.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
    print_summary(parsed, log_path)
    print(f"[summary] {summary_path}")


if __name__ == "__main__":
    main()
