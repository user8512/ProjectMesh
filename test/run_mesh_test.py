import argparse
import subprocess
from pathlib import Path


def run_command(cmd, cwd):
    print("[run]", " ".join(str(x) for x in cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def executable_path(root):
    candidates = [
        root / "build" / "meshblock_test.exe",
        root / "build" / "Release" / "meshblock_test.exe",
        root / "build" / "Debug" / "meshblock_test.exe",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def main():
    parser = argparse.ArgumentParser(description="Build and run MeshBlock clustering test.")
    parser.add_argument("mesh", help="Input .mesh file, e.g. input/bunny_hex.mesh")
    parser.add_argument("-k", "--clusters", type=int, default=4, help="Number of clusters/blocks.")
    parser.add_argument("--output-mesh", default="output/output.mesh", help="Output global .mesh path.")
    parser.add_argument("--blocks-dir", default="output/blocks", help="Output blocks directory.")
    parser.add_argument("--build-dir", default="build", help="CMake build directory.")
    parser.add_argument("--config", default="Release", help="CMake build config for multi-config generators.")
    parser.add_argument("--skip-build", action="store_true", help="Skip CMake configure/build.")
    parser.add_argument("--visualize", action="store_true", help="Open PyVista visualization after running.")
    parser.add_argument("--show-edges", action="store_true", help="Pass --show-edges to visualization.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    build_dir = root / args.build_dir

    if not args.skip_build:
        run_command(["cmake", "-S", ".", "-B", str(build_dir)], cwd=root)
        run_command(["cmake", "--build", str(build_dir), "--config", args.config], cwd=root)

    exe = executable_path(root)
    if not exe.exists():
        raise SystemExit(f"meshblock_test executable not found: {exe}")

    run_command(
        [
            str(exe),
            args.mesh,
            args.output_mesh,
            args.blocks_dir,
            str(args.clusters),
        ],
        cwd=root,
    )

    if args.visualize:
        viz_cmd = [
            "python",
            "test/visualize_blocks.py",
            "--blocks-dir",
            args.blocks_dir,
        ]
        if args.show_edges:
            viz_cmd.append("--show-edges")
        run_command(viz_cmd, cwd=root)


if __name__ == "__main__":
    main()
