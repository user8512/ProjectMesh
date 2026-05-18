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


def configure_command(build_dir, device):
    cmd = [
        "cmake",
        "-S",
        ".",
        "-B",
        str(build_dir),
        "-DPROJECTMESH_BUILD_VIEWER=ON",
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


def main():
    parser = argparse.ArgumentParser(description="Build and launch the ProjectMesh OpenGL viewer.")
    parser.add_argument(
        "mesh",
        nargs="?",
        help="Optional input mesh file. A bare name such as cow.mesh resolves to input/cow.mesh. "
             "Omit it to open an empty viewer and use Import from the GUI.",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "gpu"],
        default="gpu",
        help="Build/run backend for subdivision. Defaults to gpu; use --device cpu for CPU fallback build.",
    )
    parser.add_argument(
        "--build-dir",
        default=None,
        help="CMake build directory. Defaults to build_cuda for gpu and build_cpu for cpu.",
    )
    parser.add_argument("--config", default="Release", help="CMake config for multi-config generators.")
    parser.add_argument("--skip-build", action="store_true", help="Skip CMake configure/build.")
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="Validate mesh loading and boundary extraction without opening a window.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    if args.extract_only and not args.mesh:
        raise SystemExit("--extract-only requires an input mesh")
    mesh_path = resolve_mesh_path(root, args.mesh) if args.mesh else None
    build_dir = root / (args.build_dir or ("build_cuda" if args.device == "gpu" else "build_cpu"))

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
                "meshblock_viewer",
            ],
            cwd=root,
        )

    exe = viewer_executable(build_dir, args.config)
    if not exe.exists():
        raise SystemExit(f"meshblock_viewer executable not found: {exe}")

    cmd = [str(exe)]
    if mesh_path is not None:
        cmd.append(str(mesh_path))
    if args.extract_only:
        cmd.append("--extract-only")
    run_command(cmd, cwd=root)


if __name__ == "__main__":
    main()
