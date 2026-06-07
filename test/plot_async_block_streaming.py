import argparse
from pathlib import Path


def _require_matplotlib():
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
    except ImportError as exc:
        raise SystemExit(
            "matplotlib is required. Install it with: python -m pip install matplotlib"
        ) from exc
    return plt, FancyArrowPatch, Patch, Rectangle


COLORS = {
    "preprocess": "#4e79a7",
    "build": "#f28e2b",
    "gpu": "#59a14f",
    "merge": "#af7aa1",
    "baseline": "#bab0ac",
    "memory": "#e15759",
    "arrow": "#4d4d4d",
}


def add_bar(ax, rectangle_cls, y, start, width, color, label=None, height=0.52, alpha=1.0, text_color="white"):
    rect = rectangle_cls(
        (start, y - height / 2.0),
        width,
        height,
        facecolor=color,
        edgecolor="white",
        linewidth=1.2,
        alpha=alpha,
    )
    ax.add_patch(rect)
    if label:
        ax.text(
            start + width / 2.0,
            y,
            label,
            ha="center",
            va="center",
            fontsize=8.5,
            color=text_color,
            weight="bold",
        )
    return rect


def add_arrow(ax, arrow_cls, x0, y0, x1, y1):
    arrow = arrow_cls(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>",
        mutation_scale=8,
        linewidth=1.0,
        color=COLORS["arrow"],
        alpha=0.7,
        shrinkA=2,
        shrinkB=2,
    )
    ax.add_patch(arrow)


def draw_streaming_panel(ax, arrow_cls, rectangle_cls):
    y_global = 4.0
    y_builder = 3.0
    y_gpu = 2.0
    y_merge = 1.0

    ax.text(-0.25, y_global, "CPU global", ha="right", va="center", fontsize=10)
    ax.text(-0.25, y_builder, "CPU block build", ha="right", va="center", fontsize=10)
    ax.text(-0.25, y_gpu, "GPU local work", ha="right", va="center", fontsize=10)
    ax.text(-0.25, y_merge, "CPU merge", ha="right", va="center", fontsize=10)

    add_bar(ax, rectangle_cls, y_global, 0.0, 1.05, COLORS["preprocess"], "global ids")
    add_bar(ax, rectangle_cls, y_global, 1.05, 0.95, COLORS["preprocess"], "centroids")
    add_bar(ax, rectangle_cls, y_global, 2.0, 0.95, COLORS["preprocess"], "partition")
    add_bar(ax, rectangle_cls, y_global, 2.95, 1.1, COLORS["preprocess"], "v-cell CSR")

    build_starts = [4.10, 4.85, 5.60, 6.35]
    gpu_starts = [4.95, 5.70, 6.45, 7.20]
    merge_starts = [8.45, 8.95, 9.45, 9.95]
    blocks = ["B0", "B1", "B2", "B3"]

    for i, block in enumerate(blocks):
        add_bar(
            ax,
            rectangle_cls,
            y_builder,
            build_starts[i],
            0.90,
            COLORS["build"],
            f"{block} raw\nMeshBlock",
        )
        add_bar(
            ax,
            rectangle_cls,
            y_gpu,
            gpu_starts[i],
            1.85,
            COLORS["gpu"],
            f"{block} local\nTCSR/TCSC + subdiv",
        )
        add_arrow(ax, arrow_cls, build_starts[i] + 0.90, y_builder, gpu_starts[i], y_gpu)
        add_bar(ax, rectangle_cls, y_merge, merge_starts[i], 0.40, COLORS["merge"], block)
        add_arrow(ax, arrow_cls, gpu_starts[i] + 1.85, y_gpu, merge_starts[i], y_merge)

    ax.add_patch(
        rectangle_cls(
            (4.0, 1.55),
            5.55,
            1.85,
            fill=False,
            linestyle="--",
            linewidth=1.1,
            edgecolor=COLORS["memory"],
            alpha=0.9,
        )
    )
    ax.text(
        6.75,
        3.48,
        "only active block-local operators are resident",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color=COLORS["memory"],
    )

    ax.text(
        0.0,
        4.75,
        "Streaming subdivision pass",
        ha="left",
        va="center",
        fontsize=12,
        weight="bold",
    )
    ax.text(
        4.7,
        0.35,
        "Block i can enter CUDA while the CPU prepares Block i+1",
        ha="left",
        va="center",
        fontsize=9,
        color="#333333",
    )

    ax.set_xlim(-1.7, 10.7)
    ax.set_ylim(0.1, 5.0)
    ax.set_yticks([])
    ax.set_xlabel("time")
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.grid(True, axis="x", linestyle=":", alpha=0.25)


def draw_concept_panel(ax, rectangle_cls):
    y_stream_cpu = 2.35
    y_stream_gpu = 1.75
    y_base = 0.65

    ax.text(-0.25, y_stream_cpu, "streaming CPU", ha="right", va="center", fontsize=9)
    ax.text(-0.25, y_stream_gpu, "streaming GPU", ha="right", va="center", fontsize=9)
    ax.text(-0.25, y_base, "Serialized", ha="right", va="center", fontsize=9)

    for index, start in enumerate([0.0, 0.65, 1.30, 1.95], start=1):
        add_bar(ax, rectangle_cls, y_stream_cpu, start, 0.55, COLORS["build"], f"Block {index}", height=0.32)
    for index, start in enumerate([0.55, 1.20, 1.85, 2.50], start=1):
        add_bar(ax, rectangle_cls, y_stream_gpu, start, 1.10, COLORS["gpu"], f"Block {index}", height=0.32)

    serialized_blocks = [
        (0.00, 0.58, COLORS["build"], "Block 1"),
        (0.58, 0.58, COLORS["build"], "Block 2"),
        (1.16, 0.58, COLORS["build"], "Block 3"),
        (1.74, 0.58, COLORS["build"], "Block 4"),
        (2.45, 0.52, COLORS["gpu"], "Block 1"),
        (2.97, 0.52, COLORS["gpu"], "Block 2"),
        (3.49, 0.52, COLORS["gpu"], "Block 3"),
        (4.01, 0.52, COLORS["gpu"], "Block 4"),
    ]
    for start, width, color, label in serialized_blocks:
        add_bar(ax, rectangle_cls, y_base, start, width, color, label, height=0.42)
    add_bar(ax, rectangle_cls, y_base, 4.65, 0.50, COLORS["merge"], "merge", height=0.42)

    ax.text(
        0.0,
        3.05,
        "Conceptual block-streaming schedule",
        ha="left",
        va="center",
        fontsize=11,
        weight="bold",
    )
    ax.text(
        0.0,
        2.78,
        "Blocks are submitted to CUDA as soon as local data becomes available",
        ha="left",
        va="center",
        fontsize=8.5,
        color="#444444",
    )

    ax.set_xlim(-1.35, 5.35)
    ax.set_ylim(0.15, 3.25)
    ax.set_yticks([])
    ax.set_xlabel("time")
    ax.set_xticks([])
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.grid(True, axis="x", linestyle=":", alpha=0.25)


def plot_async_block_streaming(output_base, show=False):
    plt, arrow_cls, patch_cls, rectangle_cls = _require_matplotlib()
    fig, ax = plt.subplots(figsize=(8.2, 3.0), constrained_layout=True)
    draw_concept_panel(ax, rectangle_cls)

    legend_items = [
        patch_cls(facecolor=COLORS["preprocess"], label="CPU global preprocessing"),
        patch_cls(facecolor=COLORS["build"], label="CPU block assembly"),
        patch_cls(facecolor=COLORS["gpu"], label="CUDA local operators/subdivision"),
        patch_cls(facecolor=COLORS["merge"], label="CPU remap/merge"),
    ]
    fig.legend(
        handles=legend_items,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
        fontsize=9,
    )

    png_path = output_base.with_suffix(".png")
    pdf_path = output_base.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Draw the asynchronous block-streaming subdivision schematic."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output") / "plots" / "async_block_streaming",
        help="Output path without extension, or with .png/.pdf extension.",
    )
    parser.add_argument("--show", action="store_true", help="Display the figure after saving.")
    return parser.parse_args()


def main():
    args = parse_args()
    output_base = args.output
    if output_base.suffix:
        output_base = output_base.with_suffix("")
    output_base.parent.mkdir(parents=True, exist_ok=True)
    plot_async_block_streaming(output_base, show=args.show)


if __name__ == "__main__":
    main()
