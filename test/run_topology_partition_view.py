import argparse
import os
import re
import subprocess
import time
from pathlib import Path

from visualize_blocks import (
    CAMERA_VIEWS,
    block_mesh_files,
    parse_quat,
    parse_vec3,
    render_global_partition,
    render_one_block,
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


def configure_command(build_dir):
    return [
        "cmake",
        "-S",
        ".",
        "-B",
        str(build_dir),
        "-DPROJECTMESH_ENABLE_CUDA=OFF",
        "-DPROJECTMESH_BUILD_VIEWER=OFF",
    ]


def executable_path(build_dir, config):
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


def run_command(cmd, cwd, env=None, capture=False):
    print("[run]", " ".join(str(x) for x in cmd), flush=True)
    if capture:
        result = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=True,
        )
        return result.stdout

    subprocess.run(cmd, cwd=cwd, env=env, check=True)
    return ""


def parse_ms(output, label):
    pattern = re.compile(rf"^\s*{re.escape(label)}:\s+([0-9.]+)\s+ms\s*$", re.MULTILINE)
    match = pattern.search(output)
    return float(match.group(1)) if match else None


def print_timing_summary(output, script_wall_ms):
    print(output, end="" if output.endswith("\n") else "\n")
    fields = [
        ("read mesh", "read mesh"),
        ("build global ids", "build global ids"),
        ("partition", "partition"),
        ("topology adjacency", "topology adjacency"),
        ("topology grow", "topology grow"),
        ("mesh blocks", "mesh blocks"),
        ("write blocks", "write blocks"),
    ]
    parsed = [(name, parse_ms(output, label)) for name, label in fields]

    print("Partition timing summary")
    for name, value in parsed:
        if value is not None:
            print(f"  {name}: {value:.3f} ms")
    print(f"  script partition command wall: {script_wall_ms:.3f} ms")


def run_partition(exe, root, mesh_path, output_root, args, method, display_name):
    method_root = output_root / method
    blocks_dir = method_root / "blocks"
    source_path = method_root / "source.mesh"

    method_root.mkdir(parents=True, exist_ok=True)
    if not args.keep_output and blocks_dir.exists():
        for path in blocks_dir.glob("*"):
            if path.is_file():
                path.unlink()
        blocks_dir.rmdir()

    env = os.environ.copy()
    env["PROJECTMESH_PARTITION_METHOD"] = method
    env["PROJECTMESH_TRACE_CLUSTERING"] = "1"
    env["PROJECTMESH_KMEANS_ITERATIONS"] = str(args.kmeans_iterations)
    env["PROJECTMESH_KMEANS_CONVERGENCE_EPSILON"] = str(args.kmeans_convergence_epsilon)

    cmd = [
        str(exe),
        str(mesh_path),
        str(source_path),
        str(blocks_dir),
        str(args.clusters),
        "--target-cells-per-block",
        str(args.target_cells_per_block),
        "--single-block-max-cells",
        str(args.single_block_max_cells),
        "--write-blocks",
    ]

    print(f"\n=== {display_name} ===")
    begin = time.perf_counter()
    output = run_command(cmd, cwd=root, env=env, capture=True)
    script_wall_ms = (time.perf_counter() - begin) * 1000.0
    print_timing_summary(output, script_wall_ms)

    mesh_files = block_mesh_files(blocks_dir, "block", None)
    if not mesh_files:
        raise SystemExit(f"No block mesh files were written under {blocks_dir}")
    return blocks_dir, mesh_files


def main():
    parser = argparse.ArgumentParser(
        description="Run and visualize basic KMeans and topology-aware KMeans block partitioning."
    )
    parser.add_argument(
        "mesh",
        help="Input .mesh path or bare name under input/, e.g. cow.mesh.",
    )
    parser.add_argument(
        "-k",
        "--clusters",
        default="8",
        help="Number of blocks, or 'auto'. Defaults to 8 so small meshes are visibly partitioned.",
    )
    parser.add_argument(
        "--target-cells-per-block",
        type=int,
        default=200000,
        help="Target cells per block when --clusters=auto.",
    )
    parser.add_argument(
        "--single-block-max-cells",
        type=int,
        default=0,
        help="Auto-mode single-block threshold. Defaults to 0 to force partitioning in auto mode.",
    )
    parser.add_argument(
        "--kmeans-iterations",
        type=int,
        default=8,
        help="KMeans initialization iterations before topology-aware region growing.",
    )
    parser.add_argument(
        "--kmeans-convergence-epsilon",
        type=float,
        default=1.0e-4,
        help="Stop KMeans early when max center movement is below bbox diagonal times this value. Use 0 to disable.",
    )
    parser.add_argument("--build-dir", default="build", help="CMake build directory.")
    parser.add_argument("--config", default="Release", help="CMake config for multi-config generators.")
    parser.add_argument("--skip-build", action="store_true", help="Skip CMake configure/build.")
    parser.add_argument(
        "--output-root",
        default=None,
        help="Output directory. Defaults to output/<mesh_stem>_kmeans_partition_view.",
    )
    parser.add_argument("--keep-output", action="store_true", help="Do not remove previous block output first.")
    parser.add_argument("--show-blocks", action="store_true", help="Show each block core/ribbon view before global view.")
    parser.add_argument("--show-edges", action="store_true", help="Show hex cell edges in visualization.")
    parser.add_argument("--no-global", action="store_true", help="Skip the global partition visualization.")
    parser.add_argument("--save", default=None, help="Save screenshot path or directory instead of opening windows.")
    parser.add_argument(
        "--view",
        choices=CAMERA_VIEWS,
        default="iso",
        help="Camera view for screenshots/windows. Axis views look along the missing axis, e.g. xy looks down Z.",
    )
    parser.add_argument("--zoom", type=float, default=1.0, help="Camera zoom multiplier after fitting the mesh.")
    parser.add_argument("--camera-position", type=parse_vec3, default=None, help="Camera eye as x,y,z.")
    parser.add_argument("--camera-focal-point", type=parse_vec3, default=None, help="Camera target as x,y,z.")
    parser.add_argument("--camera-view-up", type=parse_vec3, default=None, help="Camera up vector as x,y,z.")
    parser.add_argument("--model-quat", type=parse_quat, default=None, help="Model rotation quaternion as w,x,y,z.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    mesh_path = resolve_mesh_path(root, args.mesh)
    output_root = Path(args.output_root) if args.output_root else root / "output" / f"{mesh_path.stem}_kmeans_partition_view"
    if not output_root.is_absolute():
        output_root = root / output_root

    build_dir = Path(args.build_dir)
    if not build_dir.is_absolute():
        build_dir = root / build_dir

    output_root.mkdir(parents=True, exist_ok=True)

    if not args.skip_build:
        run_command(configure_command(build_dir), cwd=root)
        run_command(
            ["cmake", "--build", str(build_dir), "--config", args.config, "--target", "meshblock_test"],
            cwd=root,
        )

    exe = executable_path(build_dir, args.config)
    if not exe.exists():
        raise SystemExit(f"meshblock_test executable not found: {exe}")

    runs = [
        ("kmeans-basic", "Basic KMeans"),
        ("topology-aware", "Topology-aware KMeans"),
        ("topology-repair", "Topology-repair KMeans"),
    ]
    results = [
        (display_name, *run_partition(exe, root, mesh_path, output_root, args, method, display_name))
        for method, display_name in runs
    ]

    if args.save:
        save_path = Path(args.save)
        save_dir = save_path if not save_path.suffix else save_path.parent
        save_dir.mkdir(parents=True, exist_ok=True)
        for display_name, blocks_dir, mesh_files in results:
            safe_name = display_name.lower().replace(" ", "_").replace("-", "_")
            print(f"Visualization input ({display_name}): {blocks_dir}")
            if args.show_blocks:
                block_dir = save_dir / safe_name
                block_dir.mkdir(parents=True, exist_ok=True)
                for mesh_file in mesh_files:
                    render_one_block(
                        mesh_file,
                        block_dir / f"{mesh_file.stem}.png",
                        show_edges=args.show_edges,
                        view=args.view,
                        zoom=args.zoom,
                        camera_position=args.camera_position,
                        camera_focal_point=args.camera_focal_point,
                        camera_view_up=args.camera_view_up,
                        model_quat=args.model_quat,
                    )
            if not args.no_global:
                render_global_partition(
                    mesh_files,
                    save_dir / f"{safe_name}_global_partition.png",
                    show_edges=args.show_edges,
                    title_prefix=display_name,
                    view=args.view,
                    zoom=args.zoom,
                    camera_position=args.camera_position,
                    camera_focal_point=args.camera_focal_point,
                    camera_view_up=args.camera_view_up,
                    model_quat=args.model_quat,
                )
        print(f"Saved visualization to {save_dir}")
    else:
        for display_name, blocks_dir, mesh_files in results:
            print(f"Visualization input ({display_name}): {blocks_dir}")
            if args.show_blocks:
                for mesh_file in mesh_files:
                    render_one_block(
                        mesh_file,
                        show_edges=args.show_edges,
                        view=args.view,
                        zoom=args.zoom,
                        camera_position=args.camera_position,
                        camera_focal_point=args.camera_focal_point,
                        camera_view_up=args.camera_view_up,
                        model_quat=args.model_quat,
                    )
            if not args.no_global:
                render_global_partition(
                    mesh_files,
                    show_edges=args.show_edges,
                    title_prefix=display_name,
                    view=args.view,
                    zoom=args.zoom,
                    camera_position=args.camera_position,
                    camera_focal_point=args.camera_focal_point,
                    camera_view_up=args.camera_view_up,
                    model_quat=args.model_quat,
                )


if __name__ == "__main__":
    main()
