import argparse
from pathlib import Path

import numpy as np
import pyvista as pv


def read_mesh(path):
    vertices = []
    hexes = []

    with open(path, "r", encoding="utf-8") as f:
        tokens = f.read().split()

    i = 0
    while i < len(tokens):
        token = tokens[i]
        i += 1

        if token == "Vertices":
            n = int(tokens[i])
            i += 1
            for _ in range(n):
                vertices.append((float(tokens[i]), float(tokens[i + 1]), float(tokens[i + 2])))
                i += 4
        elif token == "Hexahedra":
            n = int(tokens[i])
            i += 1
            for _ in range(n):
                hexes.append(tuple(int(tokens[i + j]) - 1 for j in range(8)))
                i += 9
        elif token == "End":
            break
        elif token in ("MeshVersionFormatted", "Dimension"):
            i += 1

    return np.asarray(vertices, dtype=np.float64), np.asarray(hexes, dtype=np.int64)


def read_labels(path):
    labels = []
    global_cell_ids = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            global_cell_ids.append(int(fields[1]))
            labels.append(int(fields[2]))

    return np.asarray(labels, dtype=np.int32), np.asarray(global_cell_ids, dtype=np.int64)


def read_block_data(mesh_path):
    label_path = mesh_path.with_name(mesh_path.stem + "_labels.txt")
    points, hexes = read_mesh(mesh_path)
    labels, global_cell_ids = read_labels(label_path)
    if len(labels) != len(hexes):
        raise ValueError(f"label count mismatch for {mesh_path}")
    return points, hexes, labels, global_cell_ids


def build_grid(mesh_path, label_path):
    points, hexes, labels, global_cell_ids = read_block_data(mesh_path)
    cells = np.empty((len(hexes), 9), dtype=np.int64)
    cells[:, 0] = 8
    cells[:, 1:] = hexes
    celltypes = np.full(len(hexes), pv.CellType.HEXAHEDRON, dtype=np.uint8)

    grid = pv.UnstructuredGrid(cells.ravel(), celltypes, points)
    grid.cell_data["block_label"] = labels
    grid.cell_data["global_cell_id"] = global_cell_ids
    return grid


def build_global_core_grid(mesh_files):
    points = []
    point_key_to_id = {}
    cells = []
    block_ids = []
    seen_global_cells = set()

    def local_point_id(point):
        key = tuple(round(float(x), 12) for x in point)
        existing = point_key_to_id.get(key)
        if existing is not None:
            return existing
        new_id = len(points)
        point_key_to_id[key] = new_id
        points.append(tuple(float(x) for x in point))
        return new_id

    for block_id, mesh_path in enumerate(mesh_files):
        block_points, block_hexes, labels, global_cell_ids = read_block_data(mesh_path)
        for local_cell_id, label in enumerate(labels):
            if label != 1:
                continue
            global_cell_id = int(global_cell_ids[local_cell_id])
            if global_cell_id in seen_global_cells:
                continue
            seen_global_cells.add(global_cell_id)

            local_hex = block_hexes[local_cell_id]
            cells.append([local_point_id(block_points[v]) for v in local_hex])
            block_ids.append(block_id)

    if not cells:
        return pv.UnstructuredGrid()

    cell_array = np.empty((len(cells), 9), dtype=np.int64)
    cell_array[:, 0] = 8
    cell_array[:, 1:] = np.asarray(cells, dtype=np.int64)
    celltypes = np.full(len(cells), pv.CellType.HEXAHEDRON, dtype=np.uint8)

    grid = pv.UnstructuredGrid(cell_array.ravel(), celltypes, np.asarray(points, dtype=np.float64))
    grid.cell_data["block_id"] = np.asarray(block_ids, dtype=np.int32)
    return grid


def distinct_block_colors(count):
    palette64 = [
        "#e6194b", "#3cb44b", "#4363d8", "#f58231",
        "#911eb4", "#46f0f0", "#f032e6", "#bcf60c",
        "#fabebe", "#008080", "#e6beff", "#9a6324",
        "#fffac8", "#800000", "#aaffc3", "#808000",
        "#ffd8b1", "#000075", "#808080", "#ffe119",
        "#a6cee3", "#1f78b4", "#b2df8a", "#33a02c",
        "#fb9a99", "#e31a1c", "#fdbf6f", "#ff7f00",
        "#cab2d6", "#6a3d9a", "#ffff99", "#b15928",
        "#8dd3c7", "#ffffb3", "#bebada", "#fb8072",
        "#80b1d3", "#fdb462", "#b3de69", "#fccde5",
        "#d9d9d9", "#bc80bd", "#ccebc5", "#ffed6f",
        "#1b9e77", "#d95f02", "#7570b3", "#e7298a",
        "#66a61e", "#e6ab02", "#a6761d", "#666666",
        "#7fc97f", "#beaed4", "#fdc086", "#ffff33",
        "#386cb0", "#f0027f", "#bf5b17", "#006d2c",
        "#08519c", "#a50f15", "#54278f", "#f16913",
    ]
    if count <= 0:
        return ["#4e79a7"]
    if count <= len(palette64):
        return palette64[:count]

    colors = []
    colors.extend(palette64)
    # Deterministic fallback for cases above 64 blocks. The first 64 entries remain fixed.
    for i in range(len(palette64), count):
        r = (73 * i + 47) % 256
        g = (151 * i + 101) % 256
        b = (199 * i + 173) % 256
        colors.append(f"#{r:02x}{g:02x}{b:02x}")
    return colors


def add_block(plotter, grid, title, show_edges, core_color):
    labels = grid.cell_data["block_label"]
    core_ids = np.flatnonzero(labels == 1)
    ribbon_ids = np.flatnonzero(labels == 0)
    colors = np.empty(len(labels), dtype=np.int32)
    colors[labels == 0] = 0
    colors[labels == 1] = 1
    grid.cell_data["display_label"] = colors

    plotter.add_mesh(
        grid,
        scalars="display_label",
        preference="cell",
        show_edges=show_edges,
        cmap=["#ffffff", core_color],
        clim=[0, 1],
        smooth_shading=True,
        show_scalar_bar=False,
    )

    plotter.add_text(
        f"{title}\ncore: {len(core_ids)}    ribbon: {len(ribbon_ids)}\nribbon=white",
        font_size=10,
    )
    plotter.add_axes()


def add_global_partition(plotter, grid, title, show_edges):
    block_ids = grid.cell_data["block_id"]
    unique_block_ids = np.unique(block_ids)
    max_block_id = int(unique_block_ids.max()) if len(unique_block_ids) else 0
    color_count = max(1, len(unique_block_ids))
    block_colors = distinct_block_colors(color_count)
    plotter.add_mesh(
        grid,
        scalars="block_id",
        preference="cell",
        show_edges=show_edges,
        cmap=block_colors,
        clim=[0, max_block_id],
        categories=True,
        n_colors=color_count,
        smooth_shading=True,
        show_scalar_bar=True,
        scalar_bar_args={
            "title": "block id",
            "n_labels": color_count,
            "fmt": "%.0f",
        },
    )
    plotter.add_text(title, font_size=10)
    plotter.add_axes()


def render_one_block(mesh_path, block_color, save_path=None, show_edges=True):
    label_path = mesh_path.with_name(mesh_path.stem + "_labels.txt")
    grid = build_grid(mesh_path, label_path)

    plotter = pv.Plotter(off_screen=save_path is not None)
    add_block(plotter, grid, mesh_path.stem, show_edges=show_edges, core_color=block_color)
    plotter.camera_position = "iso"

    if save_path:
        plotter.show(screenshot=str(save_path))
    else:
        plotter.show(title=f"{mesh_path.stem}: core/ribbon MeshBlock")


def render_global_partition(mesh_files, save_path=None, show_edges=False):
    grid = build_global_core_grid(mesh_files)
    plotter = pv.Plotter(off_screen=save_path is not None)
    add_global_partition(
        plotter,
        grid,
        f"global partition\nblocks: {len(mesh_files)}",
        show_edges=show_edges,
    )
    plotter.camera_position = "iso"

    if save_path:
        plotter.show(screenshot=str(save_path))
    else:
        plotter.show(title="global mesh partition")


def block_mesh_files(blocks_dir, prefix, block_id):
    if block_id is None:
        files = sorted(blocks_dir.glob(f"{prefix}_*.mesh"))
    else:
        files = [blocks_dir / f"{prefix}_{block_id:03d}.mesh"]
    return [p for p in files if p.exists()]


def resolve_blocks_dir(target, explicit_blocks_dir):
    if explicit_blocks_dir is not None:
        return Path(explicit_blocks_dir)

    target_path = Path(target)
    root = Path(__file__).resolve().parents[1]
    if target_path.exists():
        if target_path.name == "blocks":
            return target_path
        if (target_path / "blocks").exists():
            return target_path / "blocks"
        return target_path

    if target_path.parent != Path("."):
        resolved = target_path if target_path.is_absolute() else root / target_path
        return resolved if resolved.name == "blocks" else resolved / "blocks"

    return root / "output" / target / "blocks"


def main():
    parser = argparse.ArgumentParser(
        description="Visualize MeshBlock core/ribbon hexahedra with PyVista. "
                    "Without --save, opens one interactive window per block."
    )
    parser.add_argument(
        "target",
        help="Output case name such as cow_subdiv_4, or a path to an output case/blocks directory.",
    )
    parser.add_argument("--blocks-dir", default=None, help="Explicit directory containing block_XXX.mesh files.")
    parser.add_argument("--prefix", default="block", help="Block file prefix.")
    parser.add_argument("--block", type=int, default=None, help="Only visualize one block id.")
    parser.add_argument("--save", default=None, help="Save screenshot path or directory.")
    parser.add_argument("--show-edges", action="store_true", help="Show hex cell edges. Off by default for large models.")
    parser.add_argument("--show-blocks", action="store_true", help="Show/save each block before the global partition view.")
    parser.add_argument("--no-global", action="store_true", help="Do not show/save the final global partition view.")
    args = parser.parse_args()

    blocks_dir = resolve_blocks_dir(args.target, args.blocks_dir)
    mesh_files = block_mesh_files(blocks_dir, args.prefix, args.block)
    if not mesh_files:
        raise SystemExit(f"No block mesh files found in {blocks_dir}")
    block_colors = distinct_block_colors(len(mesh_files))

    if args.save:
        save_path = Path(args.save)
        if args.show_blocks and len(mesh_files) == 1 and save_path.suffix:
            render_one_block(mesh_files[0], block_colors[0], save_path, show_edges=args.show_edges)
        else:
            save_dir = save_path if not save_path.suffix else save_path.parent
            save_dir.mkdir(parents=True, exist_ok=True)
            if args.show_blocks:
                for block_id, mesh_path in enumerate(mesh_files):
                    out_path = save_dir / f"{mesh_path.stem}.png"
                    render_one_block(mesh_path, block_colors[block_id], out_path, show_edges=args.show_edges)
            if not args.no_global:
                render_global_partition(
                    mesh_files,
                    save_dir / "global_partition.png",
                    show_edges=args.show_edges,
                )
    else:
        if args.show_blocks:
            for block_id, mesh_path in enumerate(mesh_files):
                render_one_block(mesh_path, block_colors[block_id], show_edges=args.show_edges)
        if not args.no_global:
            render_global_partition(mesh_files, show_edges=args.show_edges)


if __name__ == "__main__":
    main()
