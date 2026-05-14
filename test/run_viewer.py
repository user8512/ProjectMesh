import argparse
import subprocess
from pathlib import Path


def run_command(cmd, cwd):
    print("[run]", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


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


def viewer_executable(build_dir, config):
    candidates = [
        build_dir / config / "meshblock_viewer.exe",
        build_dir / "meshblock_viewer.exe",
        build_dir / "Release" / "meshblock_viewer.exe",
        build_dir / "Debug" / "meshblock_viewer.exe",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def main():
    parser = argparse.ArgumentParser(description="Build and launch the ProjectMesh OpenGL viewer.")
    parser.add_argument(
        "mesh",
        help="Input mesh file. A bare name such as cow.mesh resolves to input/cow.mesh.",
    )
    parser.add_argument("--build-dir", default="build_cpu", help="CMake build directory.")
    parser.add_argument("--config", default="Release", help="CMake config for multi-config generators.")
    parser.add_argument("--skip-build", action="store_true", help="Skip CMake configure/build.")
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="Validate mesh loading and boundary extraction without opening a window.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    mesh_path = resolve_mesh_path(root, args.mesh)
    build_dir = root / args.build_dir

    if not args.skip_build:
        run_command(
            [
                "cmake",
                "-S",
                ".",
                "-B",
                str(build_dir),
                "-DPROJECTMESH_ENABLE_CUDA=OFF",
                "-DPROJECTMESH_BUILD_VIEWER=ON",
            ],
            cwd=root,
        )
        run_command(
            [
                "cmake",
                "--build",
                str(build_dir),
                "--config",
                args.config,
                "--target",
                "meshblock_viewer",
            ],
            cwd=root,
        )

    exe = viewer_executable(build_dir, args.config)
    if not exe.exists():
        raise SystemExit(f"meshblock_viewer executable not found: {exe}")

    cmd = [str(exe), str(mesh_path)]
    if args.extract_only:
        cmd.append("--extract-only")
    run_command(cmd, cwd=root)


if __name__ == "__main__":
    main()
