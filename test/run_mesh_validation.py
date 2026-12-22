"""验证单块与多块网格算法的一致性，并测量耗时、内存和显存。"""

import argparse
import csv
from datetime import datetime
import hashlib
from itertools import count
import json
import math
import os
from pathlib import Path
import platform
import re
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

from run_full_pipeline import (
    configure_command,
    empty_memory_metrics,
    executable_path,
    timed_run_command,
    timed_run_command_with_memory,
)
from run_mesh_performance_breakdown import parse_breakdown_output, resolve_mesh_path


ALGORITHM_LABELS = {"subdivision": "细分", "laplacian": "Laplacian平滑", "cae": "CAE优化"}
RUN_SHAPE_FIELDS = ("source_cells", "output_vertices", "output_cells", "processed_blocks")
GEOMETRY_FLOAT_FIELDS = {
    "bounding_box_diagonal", "position_tolerance", "max_position_error", "rms_position_error",
    "max_boundary_displacement",
}
DEFAULT_ABSOLUTE_TOLERANCE = 1e-6
DEFAULT_RELATIVE_TOLERANCE = 1e-6
CORRECTNESS_LABELS = {
    "reference_ready": "单块基线",
    "pass": "通过",
    "fail": "不一致",
    "error": "检查出错",
    "capacity_limit": "检查时内存不足",
    "baseline_unavailable": "单块基线不可用",
    "case_unavailable": "该配置未产生可用结果",
    "path_not_exercised": "未进入指定路径",
    "size_limit": "超过检查规模上限",
    "skipped": "按设置跳过",
}


def run_settings_name(args, build_dir):
    block_counts = (1, *dict.fromkeys(args.clusters))
    blocks = "-".join(map(str, block_counts))
    many_block_counts = len(blocks) > 32
    if many_block_counts:
        blocks = "-".join(map(str, block_counts[:3])) + f"等{len(block_counts)}组"

    def path_label(value):
        return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "-", value)[:20].rstrip(" .") or "自定义"

    config = path_label(args.config)
    memory = "不采样内存" if args.no_profile_memory else f"内存采样{args.memory_sample_interval * 1000:g}毫秒"
    if args.skip_correctness:
        check = "跳过校验"
    elif not args.max_correctness_cells:
        check = "校验不限规模"
    else:
        limit = args.max_correctness_cells
        limit_text = f"{limit // 10_000}万" if limit % 10_000 == 0 else f"{limit:,}"
        check = f"校验上限{limit_text}单元"

    parts = [f"{ALGORITHM_LABELS[args.algorithm]}验证", f"块数{blocks}", f"每组{args.repeat}次", config]
    if args.algorithm != "subdivision":
        parts.extend([f"迭代{args.iterations}次", f"步长{args.step:g}", "移动边界" if args.move_boundary else "固定边界"])
    parts.extend([memory, check])
    custom_build = args.build_dir != Path("build")
    if custom_build:
        parts.append(f"构建目录-{path_label(build_dir.resolve().name)}")
    if not args.skip_correctness:
        if args.absolute_tolerance != DEFAULT_ABSOLUTE_TOLERANCE:
            parts.append(f"绝对容差{args.absolute_tolerance:g}")
        if args.relative_tolerance != DEFAULT_RELATIVE_TOLERANCE:
            parts.append(f"相对容差{args.relative_tolerance:g}")
    if many_block_counts or custom_build or config != args.config:
        parameters = (block_counts, str(build_dir.resolve()), args.config)
        fingerprint = hashlib.sha256(json.dumps(parameters).encode()).hexdigest()[:8]
        parts.append(f"配置{fingerprint}")
    return "_".join(parts)


def create_run_directory(output_root, mesh, settings_name):
    mesh_dir = output_root / mesh.stem
    mesh_dir.mkdir(parents=True, exist_ok=True)
    for index in count(1):
        run_dir = mesh_dir / (settings_name if index == 1 else f"{settings_name}_{index:02d}")
        try:
            run_dir.mkdir()
        except FileExistsError:
            continue
        return run_dir


def environment_info(root):
    def query(command):
        try:
            return subprocess.check_output(command, cwd=root, text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
        except (OSError, subprocess.SubprocessError):
            return None

    git_status = query(["git", "status", "--porcelain"])
    return {
        "platform": platform.platform(),
        "git_commit": query(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(git_status) if git_status is not None else None,
        "nvidia_gpus": query([
            "nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader",
        ]),
    }


def run_logged(command, root, log, args=None):
    record = {"command": command, "working_directory": str(root), "log": str(log)}
    output = ""
    try:
        if args is not None and not args.no_profile_memory:
            output, elapsed, memory = timed_run_command_with_memory(
                command, root, capture=True, echo=False, print_captured=False,
                sample_interval_s=args.memory_sample_interval,
            )
        else:
            output, elapsed = timed_run_command(
                command, root, capture=True, echo=False, print_captured=False,
            )
            memory = empty_memory_metrics()
        record.update(status="ok", process_wall_ms=elapsed, memory=memory)
    except subprocess.CalledProcessError as error:
        output = error.output or ""
        capacity_limit = re.search(
            r"out of memory|cudaErrorMemoryAllocation|std::bad_alloc|bad allocation", output, re.I
        )
        record.update(status="capacity_limit" if capacity_limit else "error", returncode=error.returncode)
    log.write_text(f"cwd: {root}\n{subprocess.list2cmdline(command)}\n{output}", encoding="utf-8")
    return record, output


def operation_command(executable, mesh, clusters, args, mesh_output=None):
    flags = {"subdivision": "subdivide", "laplacian": "smooth", "cae": "cae-optimize"}
    flag = flags[args.algorithm]
    command = [str(executable), str(mesh), "source.mesh", "blocks", str(clusters), f"--profile-{flag}"]
    output_flag = "cae" if args.algorithm == "cae" else flag
    if args.algorithm != "subdivision":
        command.extend([f"--{output_flag}-iterations", str(args.iterations), f"--{output_flag}-lambda", str(args.step)])
        if args.move_boundary:
            command.append(f"--{output_flag}-move-boundary")
    if mesh_output is None:
        return command + [f"--no-{output_flag}-output"]
    return command + [f"--{flag}", f"--{output_flag}-output", str(mesh_output)]


def parse_operation_output(output, algorithm):
    timing = parse_breakdown_output(output, algorithm)
    if algorithm == "subdivision":
        for label in ("pipeline depth", "local cells total", "local cells max"):
            match = re.search(rf"{label}:\s*(\d+)", output)
            if match:
                timing[label.replace(" ", "_")] = int(match[1])
    prefix = {"subdivision": "subdivided", "laplacian": "smoothed", "cae": "optimized"}[algorithm]
    for item in ("vertices", "cells"):
        key = f"{prefix}_{item}"
        if key in timing:
            timing[f"output_{item}"] = timing[key]
    return timing


def check_run(record, output, clusters, args, previous_timing=None):
    if record["status"] != "ok":
        return
    timing = parse_operation_output(output, args.algorithm)
    record["timing"] = timing
    subdivision = args.algorithm == "subdivision"
    iterations = 1 if subdivision else args.iterations
    required = {"source_cells", "source_vertices", "output_vertices", "output_cells", "processed_blocks", "operation_ms"}
    if required - timing.keys():
        record.update(status="error", reason="缺少必要的 C++ 计时或网格字段")
    elif not math.isfinite(timing["operation_ms"]) or timing["operation_ms"] < 0:
        record.update(status="error", reason="C++ 操作计时无效")
    elif timing["source_cells"] <= 0 or timing["output_vertices"] <= 0:
        record.update(status="error", reason="输入或输出网格为空")
    elif subdivision and (timing.get("local_cells_total", 0) < timing["source_cells"]
                          or timing.get("local_cells_max", 0) <= 0):
        record.update(status="error", reason="缺少局部域统计或数据无效，请重新编译 meshblock_test")
    elif subdivision and timing["output_cells"] != timing["source_cells"] * 8:
        record.update(status="error", reason="输出网格不满足每个父单元对应八个子单元")
    elif not subdivision and (
        timing["output_cells"] != timing["source_cells"] or timing["output_vertices"] != timing["source_vertices"] or
        timing.get("iterations") != iterations
    ):
        record.update(status="error", reason="操作前后网格规模不同，或未完成指定迭代次数")
    elif (clusters == 1 and timing["processed_blocks"] != iterations) or (
        clusters > 1 and timing["processed_blocks"] <= iterations
    ):
        record.update(status="path_not_exercised", reason="实际块数未进入要求的单块或多块路径")
    elif previous_timing and any(timing[key] != previous_timing[key] for key in RUN_SHAPE_FIELDS):
        record.update(status="error", reason="重复运行的网格规模或实际块数不一致")


def check_correctness(executable, mesh, cases, mesh_dir, args):
    baseline = cases[0]
    if args.skip_correctness:
        for case in cases:
            case["correctness"] = {"status": "skipped"}
        return
    if not any(run["status"] == "ok" for run in baseline["runs"]):
        for case in cases:
            case["correctness"] = {"status": "baseline_unavailable"}
        return
    output_cells = next(run["timing"]["output_cells"] for run in baseline["runs"] if run["status"] == "ok")
    if args.max_correctness_cells and output_cells > args.max_correctness_cells:
        for case in cases:
            case["correctness"] = {"status": "size_limit"}
        return

    with TemporaryDirectory(dir=mesh_dir, prefix="correctness_") as temporary:
        mesh_path = Path(temporary)
        reference = mesh_path / "reference.mesh"
        for case in cases:
            clusters = case["clusters"]
            case_dir = mesh_dir / f"blocks_{clusters}"
            if not any(run["status"] == "ok" for run in case["runs"]):
                case["correctness"] = {"status": "case_unavailable"}
                continue
            if clusters > 1 and baseline["correctness"]["status"] != "reference_ready":
                case["correctness"] = {"status": "baseline_unavailable"}
                continue
            candidate = reference if clusters == 1 else mesh_path / "candidate.mesh"
            command = operation_command(executable, mesh, clusters, args, candidate.name)
            export, output = run_logged(command, mesh_path, case_dir / "correctness_export.log")
            measured = next(run["timing"] for run in case["runs"] if run["status"] == "ok")
            check_run(export, output, clusters, args, measured)
            result = {"status": export["status"], "export": export}
            case["correctness"] = result
            if export["status"] != "ok":
                continue
            if clusters == 1 and args.algorithm == "subdivision":
                result["status"] = "reference_ready"
                continue
            subdivision = args.algorithm == "subdivision"
            compare_flag = "--compare-subdivision-meshes" if subdivision else "--compare-same-topology-meshes"
            command = [
                str(executable), candidate.name, compare_flag, "--reference-mesh", reference.name,
                "--absolute-tolerance", str(args.absolute_tolerance), "--relative-tolerance", str(args.relative_tolerance),
            ]
            if not subdivision:
                command.extend(["--input-mesh", str(mesh)])
                if not args.move_boundary:
                    command.append("--check-fixed-boundary")
            comparison, output = run_logged(command, mesh_path, case_dir / "correctness_compare.log")
            result["comparison"] = comparison
            result["status"] = comparison["status"]
            if comparison["status"] == "ok":
                try:
                    fields = dict(line.split() for line in output.splitlines() if line.strip())
                    stats = {key: float(value) if key in GEOMETRY_FLOAT_FIELDS else int(value)
                             for key, value in fields.items()}
                    if stats["equivalent"]:
                        result.update(status="reference_ready" if clusters == 1 else "pass", **stats)
                    else:
                        result.update(status="fail", **stats)
                except (KeyError, ValueError):
                    result.update(status="error", reason="无法解析正确性比较结果")
            if clusters > 1:
                candidate.unlink()


def sample_median(values):
    samples = [value for value in values if value is not None]
    return median(samples) if samples else None


def ratio(numerator, denominator):
    return numerator / denominator if numerator is not None and denominator else None


def summarize_case(mesh, case, args, baseline=None):
    runs = case["runs"]
    successful = [run for run in runs if run["status"] == "ok"]
    first = successful[0] if successful else {}
    timing = first.get("timing", {})
    correctness = case["correctness"]
    # A single monitor poll can land in process startup and miss all subdivision allocations.
    sampled = [run["memory"] for run in successful if run["memory"]["samples"] > 1]
    cpu_peaks = [sample["peak_cpu_working_set_mb"] for sample in sampled if sample["peak_cpu_working_set_mb"]]
    gpu_samples = [sample for sample in sampled if sample["peak_gpu_used_mb"]]
    gpu_sources = {sample["gpu_memory_source"] for sample in gpu_samples}
    gpu_source = next(iter(gpu_sources)) if len(gpu_sources) == 1 else None
    medians = {key: sample_median(run["timing"].get(key) for run in successful) for key in timing}
    iterations = 1 if args.algorithm == "subdivision" else args.iterations
    processed = timing.get("processed_blocks")
    total = timing.get("local_cells_total")
    largest = timing.get("local_cells_max")
    source = timing.get("source_cells")
    row = {
        "mesh": str(mesh),
        "algorithm": args.algorithm,
        "requested_blocks": case["clusters"],
        "stream_limit": args.stream_limit if args.algorithm == "subdivision" else None,
        "pipeline_depth": timing.get("pipeline_depth"),
        "local_cells_total": total,
        "local_cells_max": largest,
        "ribbon_ratio": (total - source) / source if total and source else None,
        "load_imbalance": largest * processed / total if largest and processed and total else None,
        "actual_blocks": processed // iterations if processed is not None and processed % iterations == 0 else None,
        "performance_status": runs[-1]["status"],
        "correctness_status": correctness["status"],
        "requested_runs": args.repeat,
        "completed_runs": len(successful),
        "source_cells": timing.get("source_cells"),
        "output_cells": timing.get("output_cells"),
        "output_vertices": timing.get("output_vertices"),
        "connectivity_mismatched_cells": correctness.get("connectivity_mismatched_cells"),
        "max_position_error": correctness.get("max_position_error"),
        "rms_position_error": correctness.get("rms_position_error"),
        "position_tolerance": correctness.get("position_tolerance"),
        "vertices_over_tolerance": correctness.get("vertices_over_tolerance"),
        "nonfinite_vertex_pairs": correctness.get("nonfinite_vertex_pairs"),
        "boundary_vertices": correctness.get("boundary_vertices"),
        "max_boundary_displacement": correctness.get("max_boundary_displacement"),
        "boundary_vertices_over_tolerance": correctness.get("boundary_vertices_over_tolerance"),
        "operation_ms_median": medians.get("operation_ms"),
        "operation_ms_min": min((run["timing"]["operation_ms"] for run in successful), default=None),
        "operation_ms_max": max((run["timing"]["operation_ms"] for run in successful), default=None),
        "process_wall_ms_median": sample_median(run["process_wall_ms"] for run in successful),
        "read_mesh_ms_median": medians.get("read_mesh_ms"),
        "build_global_ids_ms_median": medians.get("build_global_ids_ms"),
        "cpu_memory_runs": len(cpu_peaks),
        "cpu_working_set_peak_mib_median": sample_median(cpu_peaks),
        "gpu_memory_runs": len(gpu_samples),
        "gpu_peak_mib_median": sample_median(sample["peak_gpu_used_mb"] for sample in gpu_samples) if gpu_source else None,
        "gpu_memory_source": gpu_source or ("mixed" if len(gpu_sources) > 1 else None),
    }
    comparable = baseline and baseline["performance_status"] == row["performance_status"] == "ok"
    row["operation_speedup_vs_single"] = (
        ratio(baseline["operation_ms_median"], row["operation_ms_median"]) if comparable else None
    )
    gpu_ratio = (
        ratio(row["gpu_peak_mib_median"], baseline["gpu_peak_mib_median"])
        if comparable and gpu_source and gpu_source == baseline["gpu_memory_source"] else None
    )
    row["gpu_reduction_pct_vs_single"] = 100 * (1 - gpu_ratio) if gpu_ratio is not None else None
    case["phase_medians"] = medians
    case["summary"] = row
    return row


def report_verdict(rows):
    if any(row["performance_status"] == "error" or row["correctness_status"] in {"fail", "error"} for row in rows):
        return "fail"
    if all(row["performance_status"] == "ok" and row["correctness_status"] in {"reference_ready", "pass"}
           for row in rows):
        return "pass"
    return "partial"


def build_readable_report(mesh, rows, verdict, args):
    def rounded(value, digits=2):
        return round(value, digits) if value is not None else None

    baseline_time = rows[0]["operation_ms_median"] if rows[0]["performance_status"] == "ok" else None
    reference = next((row for row in rows if row["source_cells"] is not None), {})
    tolerance = next((row["position_tolerance"] for row in rows if row["position_tolerance"] is not None), None)
    results = []
    for row in rows:
        elapsed = row["operation_ms_median"]
        time_ratio = ratio(elapsed, baseline_time) if row["performance_status"] == "ok" else None
        summary = {
            "块数": row["requested_blocks"],
            "正确性": CORRECTNESS_LABELS[row["correctness_status"]],
            "操作耗时中位数（ms）": rounded(elapsed),
            "耗时较单块变化（%）": rounded((time_ratio - 1) * 100, 1) if time_ratio is not None else None,
            "内存采样峰值中位数（MiB）": rounded(row["cpu_working_set_peak_mib_median"], 1),
            "显存采样峰值中位数（MiB）": rounded(row["gpu_peak_mib_median"], 1),
        }
        if row["actual_blocks"] is not None and row["actual_blocks"] != row["requested_blocks"]:
            summary["实际块数"] = row["actual_blocks"]
        if row["performance_status"] != "ok":
            summary["计时状态"] = {
                "capacity_limit": "内存或显存不足",
                "error": "运行出错",
                "path_not_exercised": "未进入指定路径",
            }[row["performance_status"]]
        if row["max_position_error"] is not None:
            summary["最大坐标误差"] = float(f"{row['max_position_error']:.4g}")
        if row["connectivity_mismatched_cells"]:
            summary["拓扑不一致的单元数"] = row["connectivity_mismatched_cells"]
        if row["vertices_over_tolerance"]:
            summary["超出坐标误差容差的顶点数"] = row["vertices_over_tolerance"]
        if row["nonfinite_vertex_pairs"]:
            summary["坐标含非有限值的顶点对数"] = row["nonfinite_vertex_pairs"]
        if row["max_boundary_displacement"] is not None:
            summary["固定边界最大位移"] = float(f"{row['max_boundary_displacement']:.4g}")
            if row["boundary_vertices_over_tolerance"]:
                summary["固定边界超容差顶点数"] = row["boundary_vertices_over_tolerance"]
        if row["gpu_reduction_pct_vs_single"] is not None:
            summary["显存较单块变化（%）"] = rounded(-row["gpu_reduction_pct_vs_single"], 1)
        results.append(summary)

    notes = ["相对单块的变化为正表示增加，为负表示减少。"]
    if any(row["cpu_working_set_peak_mib_median"] is None or row["gpu_peak_mib_median"] is None for row in rows):
        notes.append("内存或显存为 null 表示未取得可用采样。")
    if any(row["gpu_memory_source"] == "total-device-delta" for row in rows):
        notes.append("部分显存数据采用整卡增量估计，可能受其他进程影响。")
    report = {
        "网格": mesh.name,
        "算法": ALGORITHM_LABELS[args.algorithm],
        "结论": {"pass": "通过", "partial": "部分完成", "fail": "失败"}[verdict],
        "单元数": {"输入": reference.get("source_cells"), "输出": reference.get("output_cells")},
        "每组计划运行次数": rows[0]["requested_runs"],
        "通过一致性检查的多块配置数": sum(row["correctness_status"] == "pass" for row in rows),
    }
    if args.algorithm != "subdivision":
        report["操作设置"] = {"迭代次数": args.iterations, "步长": args.step, "固定边界": not args.move_boundary}
    timed = [row for row in rows if row["performance_status"] == "ok" and row["operation_ms_median"] is not None]
    if timed:
        fastest = min(timed, key=lambda row: row["operation_ms_median"])
        report["耗时最短的配置"] = {
            "块数": fastest["requested_blocks"],
            "操作耗时中位数（ms）": rounded(fastest["operation_ms_median"]),
        }
    if tolerance is not None:
        report["坐标误差容差"] = float(f"{tolerance:.4g}")
    report["各配置结果"] = results
    report["说明"] = notes
    return report


def write_json(path, report):
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meshes", nargs="*", default=["cow.mesh", "input/original/good-bracket_1.hh.sat.mesh"])
    parser.add_argument("--algorithm", choices=ALGORITHM_LABELS, default="subdivision")
    parser.add_argument("--iterations", type=int, default=1, help="Iterations for Laplacian smoothing or CAE optimization.")
    parser.add_argument("--lambda", dest="step", type=float, default=0.5, help="Step size for Laplacian or CAE.")
    parser.add_argument("--move-boundary", action="store_true", help="Allow Laplacian or CAE to move boundary vertices.")
    parser.add_argument("--clusters", type=int, nargs="+", default=[4, 16, 32], help="Multiblock cases. Single-block is always included.")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--absolute-tolerance", type=float, default=DEFAULT_ABSOLUTE_TOLERANCE)
    parser.add_argument("--relative-tolerance", type=float, default=DEFAULT_RELATIVE_TOLERANCE)
    parser.add_argument("--max-correctness-cells", type=int, default=0, help="Optional limit for output cells. Default: unlimited.")
    parser.add_argument("--skip-correctness", action="store_true")
    parser.add_argument("--no-profile-memory", action="store_true")
    parser.add_argument("--memory-sample-interval", type=float, default=0.1)
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument("--config", default="Release")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--output-dir", type=Path, help="Output root. Defaults to output/.")
    parser.add_argument("--stream-limit", type=int, default=0, help="流式细分在途任务上限，0 保持默认不限制")
    args = parser.parse_args()
    if args.stream_limit < 0 or (args.stream_limit and args.algorithm != "subdivision"):
        parser.error("--stream-limit 仅用于细分，须为非负数")
    os.environ["PROJECTMESH_STREAM_LIMIT"] = str(args.stream_limit)
    if any(not 2 <= count < 2**32 for count in args.clusters) or args.repeat < 1:
        parser.error("多块配置至少使用 2 块，重复次数至少为 1")
    if not 1 <= args.iterations < 2**32 or not 0 < args.step <= 1:
        parser.error("迭代次数至少为 1，步长须在 (0, 1] 内")
    if args.algorithm == "subdivision" and (args.iterations != 1 or args.step != 0.5 or args.move_boundary):
        parser.error("迭代次数、步长和移动边界选项仅适用于 Laplacian 或 CAE")
    if (
        args.max_correctness_cells < 0
        or not all(math.isfinite(value) and value >= 0 for value in (args.absolute_tolerance, args.relative_tolerance))
        or not math.isfinite(args.memory_sample_interval)
        or args.memory_sample_interval < 0.05
    ):
        parser.error("正确性规模上限和容差须为非负数，采样间隔至少为 0.05 秒")
    if args.algorithm == "subdivision" and os.environ.get("PROJECTMESH_DISABLE_SINGLE_BLOCK_FAST_PATH", "0") != "0":
        parser.error("请启用单块快速路径后再比较，例如把 PROJECTMESH_DISABLE_SINGLE_BLOCK_FAST_PATH 设为 0")

    root = Path(__file__).resolve().parents[1]
    meshes = [resolve_mesh_path(root, item).resolve() for item in args.meshes]
    build_dir = root / args.build_dir
    if not args.skip_build:
        subprocess.run(configure_command(build_dir), cwd=root, check=True)
        subprocess.run(
            ["cmake", "--build", str(build_dir), "--config", args.config, "--target", "meshblock_test"],
            cwd=root, check=True,
        )
    executable = executable_path(build_dir, args.config)
    if not executable.exists():
        parser.error(f"找不到可执行文件：{executable}")
    output_root = (args.output_dir or root / "output").resolve()
    settings_name = run_settings_name(args, build_dir)
    environment = environment_info(root)
    hard_failure = False
    for mesh in meshes:
        run_dir = create_run_directory(output_root, mesh, settings_name)
        mesh_dir = run_dir / "details"
        cases = [{"clusters": count, "runs": []} for count in (1, *dict.fromkeys(args.clusters))]
        for case in cases:
            (mesh_dir / f"blocks_{case['clusters']}").mkdir(parents=True)
        for run in range(1, args.repeat + 1):
            for case in cases:
                clusters = case["clusters"]
                if case["runs"] and case["runs"][-1]["status"] != "ok":
                    continue
                case_dir = mesh_dir / f"blocks_{clusters}"
                print(f"{mesh.name}: {clusters} 块，计时 {run}/{args.repeat}", flush=True)
                command = operation_command(executable, mesh, clusters, args)
                record, output = run_logged(command, case_dir, case_dir / f"run_{run:02d}.log", args)
                first_timing = case["runs"][0]["timing"] if case["runs"] else None
                check_run(record, output, clusters, args, first_timing)
                case["runs"].append(record)

        check_correctness(executable, mesh, cases, mesh_dir, args)
        model_rows = [summarize_case(mesh, cases[0], args)]
        model_rows.extend(summarize_case(mesh, case, args, model_rows[0]) for case in cases[1:])
        verdict = report_verdict(model_rows)
        hard_failure |= verdict == "fail"
        with (mesh_dir / "summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=model_rows[0].keys())
            writer.writeheader()
            writer.writerows(model_rows)
        write_json(mesh_dir / "summary.json", {
            "verdict": verdict,
            "mesh": str(mesh),
            "settings": vars(args),
            "environment": environment,
            "completed_at": datetime.now().astimezone().isoformat(),
            "executable": str(executable),
            "cases": cases,
        })
        write_json(run_dir / "report.json", build_readable_report(mesh, model_rows, verdict, args))
        for row in model_rows:
            median_ms = row["operation_ms_median"]
            timing_text = f"{median_ms:.3f} ms" if median_ms is not None else "无有效计时"
            print(f"  {row['requested_blocks']:>3} 块  计时={row['performance_status']}  "
                  f"正确性={row['correctness_status']}  中位操作耗时={timing_text}")

        print(f"{verdict}: {run_dir / 'report.json'}", flush=True)
    return int(hard_failure)


if __name__ == "__main__":
    raise SystemExit(main())
