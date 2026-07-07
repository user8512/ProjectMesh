import argparse
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections import deque
from pathlib import Path


HEX_FACES = (
    (0, 3, 2, 1),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (1, 2, 6, 5),
    (2, 3, 7, 6),
    (3, 0, 4, 7),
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


def run_captured(cmd, cwd, env=None):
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


def parse_ms(output, label):
    pattern = re.compile(rf"^\s*{re.escape(label)}:\s+([0-9.]+)\s+ms\s*$", re.MULTILINE)
    match = pattern.search(output)
    return float(match.group(1)) if match else None


def parse_int(output, label):
    pattern = re.compile(rf"^\s*{re.escape(label)}:\s+([0-9]+)\s*$", re.MULTILINE)
    match = pattern.search(output)
    return int(match.group(1)) if match else None


def read_mesh_cells(path):
    with open(path, "r", encoding="utf-8") as f:
        tokens = f.read().split()

    cells = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        i += 1
        if token == "Vertices":
            n = int(tokens[i])
            i += 1 + 4 * n
        elif token == "Hexahedra":
            n = int(tokens[i])
            i += 1
            for _ in range(n):
                cells.append(tuple(int(tokens[i + j]) - 1 for j in range(8)))
                i += 9
        elif token == "End":
            break
        elif token in ("MeshVersionFormatted", "Dimension"):
            i += 1
    return cells


def build_face_adjacency(cells):
    face_owner = {}
    adjacency = [[] for _ in cells]
    for cell_id, cell in enumerate(cells):
        for face in HEX_FACES:
            key = tuple(sorted(cell[i] for i in face))
            other = face_owner.get(key)
            if other is None:
                face_owner[key] = cell_id
            else:
                adjacency[cell_id].append(other)
                adjacency[other].append(cell_id)
    return adjacency


def read_core_labels(blocks_dir):
    cell_to_block = {}
    block_core_counts = []
    total_core = 0
    total_ribbon = 0

    label_files = sorted(blocks_dir.glob("block_*_labels.txt"))
    if not label_files:
        raise RuntimeError(f"No block label files found in {blocks_dir}")

    for block_index, label_path in enumerate(label_files):
        core_count = 0
        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                fields = line.split()
                if len(fields) < 3:
                    continue
                global_cell = int(fields[1])
                is_core = int(fields[2]) == 1
                if is_core:
                    cell_to_block[global_cell] = block_index
                    core_count += 1
                    total_core += 1
                else:
                    total_ribbon += 1
        block_core_counts.append(core_count)

    return cell_to_block, block_core_counts, total_core, total_ribbon


def average_components(cell_to_block, block_core_counts, adjacency):
    by_block = [set() for _ in block_core_counts]
    for cell, block in cell_to_block.items():
        by_block[block].add(cell)

    component_counts = []
    for block, cells in enumerate(by_block):
        visited = set()
        components = 0
        for start in cells:
            if start in visited:
                continue
            components += 1
            queue = deque([start])
            visited.add(start)
            while queue:
                current = queue.popleft()
                for nb in adjacency[current]:
                    if nb in cells and nb not in visited:
                        visited.add(nb)
                        queue.append(nb)
        component_counts.append(components)
    return sum(component_counts) / len(component_counts) if component_counts else 0.0


def coefficient_of_variation(values):
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    if mean == 0:
        return 0.0
    variance = sum((x - mean) * (x - mean) for x in values) / len(values)
    return math.sqrt(variance) / mean


def cut_ratio(cell_to_block, adjacency):
    total_pairs = 0
    cut_pairs = 0
    for cell, neighbors in enumerate(adjacency):
        block = cell_to_block.get(cell)
        for nb in neighbors:
            if nb <= cell:
                continue
            nb_block = cell_to_block.get(nb)
            if block is None or nb_block is None:
                continue
            total_pairs += 1
            if block != nb_block:
                cut_pairs += 1
    return 100.0 * cut_pairs / total_pairs if total_pairs else 0.0


def compute_metrics(blocks_dir, adjacency):
    cell_to_block, block_core_counts, total_core, total_ribbon = read_core_labels(blocks_dir)
    return {
        "components": average_components(cell_to_block, block_core_counts, adjacency),
        "cvs": coefficient_of_variation(block_core_counts),
        "rcut": cut_ratio(cell_to_block, adjacency),
        "redundancy": 100.0 * total_ribbon / total_core if total_core else 0.0,
        "blocks": len(block_core_counts),
    }


def run_partition(root, exe, mesh_path, output_root, clusters, args, method):
    method_root = output_root / method
    blocks_dir = method_root / "blocks"
    if method_root.exists():
        shutil.rmtree(method_root)
    method_root.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PROJECTMESH_PARTITION_METHOD"] = method
    env["PROJECTMESH_TRACE_CLUSTERING"] = "1"
    env["PROJECTMESH_KMEANS_ITERATIONS"] = str(args.kmeans_iterations)
    env["PROJECTMESH_KMEANS_CONVERGENCE_EPSILON"] = str(args.kmeans_convergence_epsilon)

    cmd = [
        str(exe),
        str(mesh_path),
        str(method_root / "source.mesh"),
        str(blocks_dir),
        str(clusters),
        "--target-cells-per-block",
        str(args.target_cells_per_block),
        "--single-block-max-cells",
        str(args.single_block_max_cells),
    ]
    cmd.append("--write-blocks" if args.write_blocks else "--write-block-labels")
    output = run_captured(cmd, cwd=root, env=env)
    return {
        "blocks_dir": blocks_dir,
        "partition_ms": parse_ms(output, "partition"),
        "mesh_blocks_ms": parse_ms(output, "mesh blocks"),
        "block_labels_ms": parse_ms(output, "write block labels"),
        "write_blocks_ms": parse_ms(output, "write blocks"),
        "kmeans_iterations": parse_int(output, "kmeans iterations"),
    }


def print_table(rows):
    headers = [
        "method",
        "partition_ms",
        "output_ms",
        "C",
        "CVs",
        "Rcut_%",
        "Rredundancy_%",
    ]
    print(" ".join(f"{h:>16}" for h in headers))
    for row in rows:
        output_ms = row["block_labels_ms"]
        if output_ms is None:
            output_ms = row["write_blocks_ms"]
        print(
            f"{row['method']:>16}"
            f"{row['partition_ms']:16.3f}"
            f"{output_ms:16.3f}"
            f"{row['components']:16.3f}"
            f"{row['cvs']:16.3f}"
            f"{row['rcut']:16.3f}"
            f"{row['redundancy']:16.3f}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Compare basic KMeans and topology-aware KMeans partitioning time and topology metrics."
    )
    parser.add_argument("mesh", help="Input .mesh path or bare name under input/, e.g. cow.mesh.")
    parser.add_argument("-k", "--clusters", default="8", help="Number of blocks, or 'auto'.")
    parser.add_argument("--target-cells-per-block", type=int, default=200000)
    parser.add_argument("--single-block-max-cells", type=int, default=0)
    parser.add_argument(
        "--kmeans-iterations",
        type=int,
        default=8,
        help="KMeans initialization iterations used by both basic and topology-aware modes.",
    )
    parser.add_argument(
        "--kmeans-convergence-epsilon",
        type=float,
        default=1.0e-4,
        help="Stop KMeans early when max center movement is below bbox diagonal times this value. Use 0 to disable.",
    )
    parser.add_argument("--build-dir", default="build")
    parser.add_argument("--config", default="Release")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument(
        "--output-root",
        default=None,
        help="Where to keep block outputs when --write-blocks is set. Defaults to output/<mesh_stem>_kmeans_compare.",
    )
    parser.add_argument(
        "--write-blocks",
        action="store_true",
        help="Keep generated block .mesh and label files. By default they are written to a temporary directory and removed.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    mesh_path = resolve_mesh_path(root, args.mesh)
    build_dir = Path(args.build_dir)
    if not build_dir.is_absolute():
        build_dir = root / build_dir

    if not args.skip_build:
        run_captured(configure_command(build_dir), cwd=root)
        run_captured(
            ["cmake", "--build", str(build_dir), "--config", args.config, "--target", "meshblock_test"],
            cwd=root,
        )

    exe = executable_path(build_dir, args.config)
    if not exe.exists():
        raise SystemExit(f"meshblock_test executable not found: {exe}")

    cells = read_mesh_cells(mesh_path)
    adjacency = build_face_adjacency(cells)

    if args.write_blocks:
        output_root = Path(args.output_root) if args.output_root else root / "output" / f"{mesh_path.stem}_kmeans_compare"
        if not output_root.is_absolute():
            output_root = root / output_root
        output_root.mkdir(parents=True, exist_ok=True)
        temp_context = None
    else:
        temp_parent = root / "output"
        temp_parent.mkdir(parents=True, exist_ok=True)
        temp_context = tempfile.TemporaryDirectory(
            prefix=f"_tmp_{mesh_path.stem}_kmeans_compare_",
            dir=temp_parent,
        )
        output_root = Path(temp_context.name)

    try:
        rows = []
        for method in ("kmeans-basic", "topology-aware", "topology-repair"):
            result = run_partition(root, exe, mesh_path, output_root, args.clusters, args, method)
            metrics = compute_metrics(result["blocks_dir"], adjacency)
            rows.append({"method": method, **result, **metrics})
    finally:
        if temp_context is not None:
            temp_context.cleanup()

    print(f"mesh: {mesh_path}")
    print(f"cells: {len(cells)}")
    print(f"blocks: {rows[0]['blocks'] if rows else args.clusters}")
    actual_iters = rows[0]["kmeans_iterations"] if rows else None
    if actual_iters is not None:
        print(f"actual_kmeans_iters: {actual_iters}")
    print(f"kmeans_convergence_epsilon: {args.kmeans_convergence_epsilon}")
    print_table(rows)


if __name__ == "__main__":
    main()
