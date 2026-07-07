import argparse
from pathlib import Path


HEX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)

HEX_FACES = (
    (0, 1, 2, 3),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (1, 2, 6, 5),
    (2, 3, 7, 6),
    (3, 0, 4, 7),
)


def project_root():
    return Path(__file__).resolve().parents[1]


def resolve_mesh_path(mesh_arg):
    path = Path(mesh_arg)
    if path.exists():
        return path

    root = project_root()
    if not path.is_absolute() and path.parent == Path("."):
        input_path = root / "input" / path
        if input_path.exists():
            return input_path

    if not path.is_absolute():
        project_path = root / path
        if project_path.exists():
            return project_path

    raise SystemExit(f"Input mesh not found: {mesh_arg}")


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
            count = int(tokens[i])
            i += 1
            for _ in range(count):
                vertices.append((
                    float(tokens[i]),
                    float(tokens[i + 1]),
                    float(tokens[i + 2]),
                ))
                i += 4
        elif token == "Hexahedra":
            count = int(tokens[i])
            i += 1
            for _ in range(count):
                hexes.append(tuple(int(tokens[i + j]) - 1 for j in range(8)))
                i += 9
        elif token in ("MeshVersionFormatted", "Dimension"):
            i += 1
        elif token == "End":
            break

    return vertices, hexes


def mesh_stats(hexes):
    edges = set()
    faces = set()

    for cell in hexes:
        for a, b in HEX_EDGES:
            edges.add(tuple(sorted((cell[a], cell[b]))))
        for face in HEX_FACES:
            faces.add(tuple(sorted(cell[v] for v in face)))

    return len(edges), len(faces), len(hexes)


def main():
    parser = argparse.ArgumentParser(
        description="Count vertices, unique edges, unique faces, and hex cells in a MEDIT .mesh file."
    )
    parser.add_argument("mesh", help="Path to .mesh file, or a filename under input/")
    args = parser.parse_args()

    mesh_path = resolve_mesh_path(args.mesh)
    vertices, hexes = read_mesh(mesh_path)
    edge_count, face_count, cell_count = mesh_stats(hexes)

    print(f"mesh: {mesh_path}")
    print(f"vertices: {len(vertices)}")
    print(f"edges:    {edge_count}")
    print(f"faces:    {face_count}")
    print(f"hexes:    {cell_count}")


if __name__ == "__main__":
    main()
