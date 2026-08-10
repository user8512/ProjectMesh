import argparse
from pathlib import Path

import matplotlib.pyplot as plt


DEFAULT_BLOCK_COUNTS = [1, 8, 32]
DEFAULT_TIMES_MS = [90695.34, 24000, 12667]


def parse_csv_numbers(text, cast):
    values = []
    for item in text.split(","):
        item = item.strip()
        if item:
            values.append(cast(item))
    return values


def main():
    parser = argparse.ArgumentParser(
        description="Plot subdivision execution time under global and topology-aware block partitioning."
    )
    parser.add_argument(
        "--blocks",
        default=",".join(str(x) for x in DEFAULT_BLOCK_COUNTS),
        help="Comma-separated block counts. Default: 1,8,32.",
    )
    parser.add_argument(
        "--times-ms",
        default=",".join(str(x) for x in DEFAULT_TIMES_MS),
        help="Comma-separated subdivision execution times in milliseconds.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output image path. Default: output/subdivision_block_scaling.png.",
    )
    args = parser.parse_args()

    block_counts = parse_csv_numbers(args.blocks, int)
    times_ms = parse_csv_numbers(args.times_ms, float)
    if len(block_counts) != len(times_ms):
        raise SystemExit("--blocks and --times-ms must contain the same number of values")

    root = Path(__file__).resolve().parents[1]
    output_path = Path(args.output) if args.output else root / "output" / "subdivision_block_scaling.png"
    if not output_path.is_absolute():
        output_path = root / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.weight": "bold",
            "font.size": 12,
            "axes.titlesize": 15,
            "axes.labelsize": 15.6,
            "axes.labelweight": "bold",
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
        }
    )

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=180)
    x_positions = list(range(len(block_counts)))
    bar_colors = ["#d62728", "#1f77b4", "#1f77b4"]
    bars = ax.bar(
        x_positions,
        times_ms,
        color=bar_colors,
        width=0.58,
        edgecolor="#222222",
        linewidth=0.8,
    )

    ax.set_xlabel("Number of blocks")
    ax.set_ylabel("Execution time (ms)")
    ax.set_xticks(x_positions)
    x_labels = [str(x) for x in block_counts]
    if x_labels:
        x_labels[0] = f"{x_labels[0]} (Global)"
    ax.set_xticklabels(x_labels)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")
    ax.set_xlim(min(x_positions) - 0.35, max(x_positions) + 0.35)
    ax.set_ylim(0, 100000)
    ax.grid(True, which="major", axis="both", linestyle="--", linewidth=0.7, alpha=0.35)
    for bar, y in zip(bars, times_ms):
        ax.annotate(
            f"{y:,.0f}",
            xy=(bar.get_x() + bar.get_width() / 2.0, y),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=13.5,
            fontweight="bold",
            color="#333333",
        )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    print(f"[saved] {output_path}")


if __name__ == "__main__":
    main()
