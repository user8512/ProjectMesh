import argparse
from pathlib import Path

import numpy as np
import pyvista as pv


DISTINCT_BLOCK_COLORS_32 = [
    "#4e79a7", "#f28e2b", "#59a14f", "#e15759",
    "#b07aa1", "#edc948", "#76b7b2", "#ff9da7",
    "#9c755f", "#bab0ac", "#1f77b4", "#ff7f0e",
    "#2ca02c", "#d62728", "#9467bd", "#8c564b",
    "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#393b79", "#637939", "#8c6d31", "#843c39",
    "#7b4173", "#3182bd", "#31a354", "#756bb1",
    "#636363", "#e6550d", "#969696", "#6baed6",
]


def generated_distinct_colors(count):
    import colorsys

    colors = []
    golden_ratio = 0.618033988749895
    hue = 0.11
    for i in range(count):
        hue = (hue + golden_ratio) % 1.0
        saturation = 0.62 + 0.18 * (i % 2)
        value = 0.86 - 0.12 * ((i // 2) % 2)
        r, g, b = colorsys.hsv_to_rgb(hue, saturation, value)
        colors.append("#%02x%02x%02x" % (int(r * 255), int(g * 255), int(b * 255)))
    return colors


def block_color_palette(color_count):
    if color_count <= len(DISTINCT_BLOCK_COLORS_32):
        return DISTINCT_BLOCK_COLORS_32[:color_count]
    return generated_distinct_colors(color_count)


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


def add_block(plotter, grid, title, show_edges):
    labels = grid.cell_data["block_label"]
    core_ids = np.flatnonzero(labels == 1)
    ribbon_ids = np.flatnonzero(labels == 0)

    plotter.add_mesh(
        grid,
        scalars="block_label",
        preference="cell",
        show_edges=show_edges,
        cmap=["#f28e2b", "#4e79a7"],
        clim=[0, 1],
        smooth_shading=True,
        show_scalar_bar=False,
    )

    plotter.add_text(
        f"{title}\ncore: {len(core_ids)}    ribbon: {len(ribbon_ids)}\nblue=core    orange=ribbon",
        font_size=10,
    )
    plotter.add_axes()


def add_global_partition(plotter, grid, title, show_edges):
    block_ids = grid.cell_data["block_id"]
    unique_block_ids = np.unique(block_ids)
    max_block_id = int(unique_block_ids.max()) if len(unique_block_ids) else 0
    color_count = max(1, len(unique_block_ids))
    plotter.add_mesh(
        grid,
        scalars="block_id",
        preference="cell",
        show_edges=show_edges,
        cmap=block_color_palette(color_count),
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


def render_one_block(mesh_path, save_path=None, show_edges=True):
    label_path = mesh_path.with_name(mesh_path.stem + "_labels.txt")
    grid = build_grid(mesh_path, label_path)

    plotter = pv.Plotter(off_screen=save_path is not None)
    add_block(plotter, grid, mesh_path.stem, show_edges=show_edges)
    plotter.camera_position = "iso"

    if save_path:
        plotter.show(screenshot=str(save_path))
    else:
        plotter.show(title=f"{mesh_path.stem}: core/ribbon MeshBlock")


def render_global_partition(mesh_files, save_path=None, show_edges=False, title_prefix=None):
    grid = build_global_core_grid(mesh_files)
    plotter = pv.Plotter(off_screen=save_path is not None)
    title = f"global partition\nblocks: {len(mesh_files)}"
    if title_prefix:
        title = f"{title_prefix}\n{title}"
    add_global_partition(
        plotter,
        grid,
        title,
        show_edges=show_edges,
    )
    plotter.camera_position = "iso"

    if save_path:
        plotter.show(screenshot=str(save_path))
    else:
        plotter.show(title=title_prefix or "global mesh partition")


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

    if args.save:
        save_path = Path(args.save)
        if args.show_blocks and len(mesh_files) == 1 and save_path.suffix:
            render_one_block(mesh_files[0], save_path, show_edges=args.show_edges)
        else:
            save_dir = save_path if not save_path.suffix else save_path.parent
            save_dir.mkdir(parents=True, exist_ok=True)
            if args.show_blocks:
                for mesh_path in mesh_files:
                    out_path = save_dir / f"{mesh_path.stem}.png"
                    render_one_block(mesh_path, out_path, show_edges=args.show_edges)
            if not args.no_global:
                render_global_partition(
                    mesh_files,
                    save_dir / "global_partition.png",
                    show_edges=args.show_edges,
                )
    else:
        if args.show_blocks:
            for mesh_path in mesh_files:
                render_one_block(mesh_path, show_edges=args.show_edges)
        if not args.no_global:
            render_global_partition(mesh_files, show_edges=args.show_edges)


if __name__ == "__main__":
    main()
