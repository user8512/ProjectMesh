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

CAMERA_VIEWS = ("iso", "xy", "xz", "yz", "yx", "zx", "zy")


def parse_csv_floats(value, expected_count, name):
    try:
        parts = [float(part.strip()) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} must contain comma-separated numbers") from exc
    if len(parts) != expected_count:
        raise argparse.ArgumentTypeError(f"{name} must contain {expected_count} comma-separated numbers")
    return tuple(parts)


def parse_vec3(value):
    return parse_csv_floats(value, 3, "vec3")


def parse_quat(value):
    return parse_csv_floats(value, 4, "quat")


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


def rotate_points_by_quat(points, quat, center=None):
    w, x, y, z = quat
    q = np.asarray([w, x, y, z], dtype=np.float64)
    norm = np.linalg.norm(q)
    if norm == 0.0:
        return points
    w, x, y, z = q / norm
    rotation = np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    if center is None:
        center = 0.5 * (points.min(axis=0) + points.max(axis=0))
    else:
        center = np.asarray(center, dtype=np.float64)
    return (points - center) @ rotation.T + center


def apply_model_quat(grid, model_quat, center=None):
    if model_quat is None or grid.n_points == 0:
        return grid
    rotated = grid.copy(deep=True)
    rotated.points = rotate_points_by_quat(rotated.points, model_quat, center=center)
    return rotated


def mesh_points_bounds(mesh_path):
    points, _ = read_mesh(mesh_path)
    if len(points) == 0:
        return None
    return points.min(axis=0), points.max(axis=0)


def global_points_center(mesh_files):
    mins = []
    maxs = []
    for mesh_path in mesh_files:
        bounds = mesh_points_bounds(mesh_path)
        if bounds is None:
            continue
        mins.append(bounds[0])
        maxs.append(bounds[1])
    if not mins:
        return None
    return 0.5 * (np.vstack(mins).min(axis=0) + np.vstack(maxs).max(axis=0))


def add_block(plotter, grid, title, show_edges, ribbon_color="#f28e2b", clean=False):
    labels = grid.cell_data["block_label"]
    core_ids = np.flatnonzero(labels == 1)
    ribbon_ids = np.flatnonzero(labels == 0)

    plotter.add_mesh(
        grid,
        scalars="block_label",
        preference="cell",
        show_edges=show_edges,
        cmap=[ribbon_color, "#4e79a7"],
        clim=[0, 1],
        smooth_shading=True,
        show_scalar_bar=False,
    )

    if not clean:
        plotter.add_text(
            f"{title}\ncore: {len(core_ids)}    ribbon: {len(ribbon_ids)}\nblue=core    orange=ribbon",
            font_size=10,
        )
        plotter.add_axes()


def add_global_partition(plotter, grid, title, show_edges, clean=False):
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
        show_scalar_bar=not clean,
        scalar_bar_args={
            "title": "block id",
            "n_labels": color_count,
            "fmt": "%.0f",
        },
    )
    if not clean:
        plotter.add_text(title, font_size=10)
        plotter.add_axes()


def add_global_partition_separate_blocks(plotter, mesh_files, show_edges, clean=False, model_quat=None):
    colors = block_color_palette(len(mesh_files))
    rotation_center = global_points_center(mesh_files) if model_quat is not None else None
    for block_id, mesh_path in enumerate(mesh_files):
        grid = apply_model_quat(
            build_grid(mesh_path, mesh_path.with_name(mesh_path.stem + "_labels.txt")),
            model_quat,
            center=rotation_center,
        )
        labels = grid.cell_data["block_label"]
        core_ids = np.flatnonzero(labels == 1)
        if len(core_ids) == 0:
            continue
        core_grid = grid.extract_cells(core_ids)
        plotter.add_mesh(
            core_grid,
            color=colors[block_id % len(colors)],
            show_edges=show_edges,
            smooth_shading=True,
        )
    if not clean:
        plotter.add_text(f"global partition\nblocks: {len(mesh_files)}", font_size=10)
        plotter.add_axes()


def apply_camera(plotter, view="iso", zoom=1.0, camera_position=None, camera_focal_point=None, camera_view_up=None):
    if camera_position is not None:
        plotter.reset_camera()
        focal_point = camera_focal_point if camera_focal_point is not None else (0.0, 0.0, 0.0)
        view_up = camera_view_up if camera_view_up is not None else (0.0, 1.0, 0.0)
        plotter.camera_position = (camera_position, focal_point, view_up)
        plotter.reset_camera_clipping_range()
    else:
        plotter.camera_position = view
        plotter.reset_camera()
    if zoom != 1.0:
        plotter.camera.zoom(zoom)


def block_id_from_mesh_path(mesh_path):
    try:
        return int(mesh_path.stem.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return 0


def render_one_block(mesh_path, save_path=None, show_edges=True, view="iso", zoom=1.0,
                     camera_position=None, camera_focal_point=None, camera_view_up=None, model_quat=None,
                     ribbon_color="#f28e2b", clean=False, core_color=None):
    label_path = mesh_path.with_name(mesh_path.stem + "_labels.txt")
    grid = apply_model_quat(build_grid(mesh_path, label_path), model_quat)

    plotter = pv.Plotter(off_screen=save_path is not None)
    if core_color is None:
        core_color = "#4e79a7"
    labels = grid.cell_data["block_label"]
    core_ids = np.flatnonzero(labels == 1)
    ribbon_ids = np.flatnonzero(labels == 0)
    if len(ribbon_ids):
        plotter.add_mesh(
            grid.extract_cells(ribbon_ids),
            color=ribbon_color,
            show_edges=show_edges,
            smooth_shading=True,
        )
    if len(core_ids):
        plotter.add_mesh(
            grid.extract_cells(core_ids),
            color=core_color,
            show_edges=show_edges,
            smooth_shading=True,
        )
    if not clean:
        plotter.add_text(
            f"{mesh_path.stem}\ncore: {len(core_ids)}    ribbon: {len(ribbon_ids)}\ncore={core_color}    ribbon={ribbon_color}",
            font_size=10,
        )
        plotter.add_axes()
    apply_camera(
        plotter,
        view=view,
        zoom=zoom,
        camera_position=camera_position,
        camera_focal_point=camera_focal_point,
        camera_view_up=camera_view_up,
    )

    if save_path:
        plotter.show(screenshot=str(save_path))
    else:
        plotter.show(title=f"{mesh_path.stem}: core/ribbon MeshBlock")


def render_global_partition(mesh_files, save_path=None, show_edges=False, title_prefix=None, view="iso", zoom=1.0,
                            camera_position=None, camera_focal_point=None, camera_view_up=None, model_quat=None,
                            clean=False, separate_blocks=False):
    plotter = pv.Plotter(off_screen=save_path is not None)
    if separate_blocks:
        add_global_partition_separate_blocks(
            plotter,
            mesh_files,
            show_edges=show_edges,
            clean=clean,
            model_quat=model_quat,
        )
    else:
        grid = apply_model_quat(build_global_core_grid(mesh_files), model_quat)
        title = f"global partition\nblocks: {len(mesh_files)}"
        if title_prefix:
            title = f"{title_prefix}\n{title}"
        add_global_partition(
            plotter,
            grid,
            title,
            show_edges=show_edges,
            clean=clean,
        )
    apply_camera(
        plotter,
        view=view,
        zoom=zoom,
        camera_position=camera_position,
        camera_focal_point=camera_focal_point,
        camera_view_up=camera_view_up,
    )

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
    parser.add_argument("--ribbon-color", default="#f28e2b", help="Ribbon cell color for per-block views.")
    parser.add_argument(
        "--block-core-global-color",
        action="store_true",
        help="Color each per-block core with the same palette entry used by the global partition view.",
    )
    parser.add_argument("--clean", action="store_true", help="Hide titles, scalar bars, and axes.")
    parser.add_argument(
        "--global-separate-blocks",
        action="store_true",
        help="Render the global view by adding each block separately instead of merging all core cells first.",
    )
    args = parser.parse_args()

    blocks_dir = resolve_blocks_dir(args.target, args.blocks_dir)
    mesh_files = block_mesh_files(blocks_dir, args.prefix, args.block)
    if not mesh_files:
        raise SystemExit(f"No block mesh files found in {blocks_dir}")
    palette = block_color_palette(max(1, len(block_mesh_files(blocks_dir, args.prefix, None))))

    def core_color_for(mesh_path):
        if not args.block_core_global_color:
            return None
        return palette[block_id_from_mesh_path(mesh_path) % len(palette)]

    if args.save:
        save_path = Path(args.save)
        if args.show_blocks and len(mesh_files) == 1 and save_path.suffix:
            render_one_block(
                mesh_files[0],
                save_path,
                show_edges=args.show_edges,
                view=args.view,
                zoom=args.zoom,
                camera_position=args.camera_position,
                camera_focal_point=args.camera_focal_point,
                camera_view_up=args.camera_view_up,
                model_quat=args.model_quat,
                ribbon_color=args.ribbon_color,
                clean=args.clean,
                core_color=core_color_for(mesh_files[0]),
            )
        else:
            save_dir = save_path if not save_path.suffix else save_path.parent
            save_dir.mkdir(parents=True, exist_ok=True)
            if args.show_blocks:
                for mesh_path in mesh_files:
                    out_path = save_dir / f"{mesh_path.stem}.png"
                    render_one_block(
                        mesh_path,
                        out_path,
                        show_edges=args.show_edges,
                        view=args.view,
                        zoom=args.zoom,
                        camera_position=args.camera_position,
                        camera_focal_point=args.camera_focal_point,
                        camera_view_up=args.camera_view_up,
                        model_quat=args.model_quat,
                        ribbon_color=args.ribbon_color,
                        clean=args.clean,
                        core_color=core_color_for(mesh_path),
                    )
            if not args.no_global:
                render_global_partition(
                    mesh_files,
                    save_dir / "global_partition.png",
                    show_edges=args.show_edges,
                    view=args.view,
                    zoom=args.zoom,
                    camera_position=args.camera_position,
                    camera_focal_point=args.camera_focal_point,
                    camera_view_up=args.camera_view_up,
                    model_quat=args.model_quat,
                    clean=args.clean,
                    separate_blocks=args.global_separate_blocks,
                )
    else:
        if args.show_blocks:
            for mesh_path in mesh_files:
                render_one_block(
                    mesh_path,
                    show_edges=args.show_edges,
                    view=args.view,
                    zoom=args.zoom,
                    camera_position=args.camera_position,
                    camera_focal_point=args.camera_focal_point,
                    camera_view_up=args.camera_view_up,
                    model_quat=args.model_quat,
                    clean=args.clean,
                    core_color=core_color_for(mesh_path),
                )
        if not args.no_global:
            render_global_partition(
                mesh_files,
                show_edges=args.show_edges,
                view=args.view,
                zoom=args.zoom,
                camera_position=args.camera_position,
                camera_focal_point=args.camera_focal_point,
                camera_view_up=args.camera_view_up,
                model_quat=args.model_quat,
                clean=args.clean,
                separate_blocks=args.global_separate_blocks,
            )


if __name__ == "__main__":
    main()
