import argparse
from pathlib import Path


MESHES = [
    "wrench",
    "dragon",
    "bunny",
    "CAD part",
    "bracket",
    "rocker arm",
    "portrait",
    "cow",
]

BLOCKED_MS = [
    4702.13,
    5286.79,
    5890.52,
    7637.14,
    8128.90,
    8940.74,
    11750.89,
    13098.16,
]

NON_BLOCKED_MS = [
    5799.15,
    8991.52,
    13581.09,
    23907.85,
    36737.92,
    60144.03,
    91755.47,
    None,
]

SPEEDUP = [
    1.23,
    1.70,
    2.31,
    3.13,
    4.52,
    6.73,
    7.81,
    None,
]


def _require_matplotlib():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit(
            "matplotlib is required. Install it with: python -m pip install matplotlib"
        ) from exc
    return plt


def _format_axes(ax, ylabel):
    ax.set_xlabel("Mesh")
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.8, alpha=0.45)
    ax.tick_params(axis="x", rotation=25)
    ax.xaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontweight("bold")
    for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
        tick_label.set_fontweight("bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_total_time(plt, output_path):
    x = list(range(len(MESHES)))
    non_blocked_values = [value if value is not None else float("nan") for value in NON_BLOCKED_MS]
    non_blocked_oom_y = max(value for value in NON_BLOCKED_MS if value is not None) * 1.05

    fig, ax = plt.subplots(figsize=(7.5, 5.0), constrained_layout=True)
    ax.plot(
        x,
        BLOCKED_MS,
        marker="o",
        linewidth=2.2,
        markersize=6,
        color="#1f77b4",
        label="Blocked",
    )
    ax.plot(
        x,
        non_blocked_values,
        marker="s",
        linewidth=2.2,
        markersize=6,
        color="#d62728",
        label="Non-blocked",
    )

    cow_index = MESHES.index("cow")
    ax.scatter(
        [cow_index],
        [non_blocked_oom_y],
        marker="x",
        s=95,
        linewidths=2.6,
        color="#d62728",
        zorder=4,
    )
    ax.plot(
        [cow_index - 1, cow_index],
        [NON_BLOCKED_MS[cow_index - 1], non_blocked_oom_y],
        linestyle=":",
        linewidth=1.8,
        color="#d62728",
        alpha=0.85,
        zorder=3,
    )
    ax.text(
        cow_index,
        non_blocked_oom_y * 0.92,
        "Non-blocked OOM",
        ha="center",
        va="top",
        fontsize=10,
        fontweight="bold",
        color="#d62728",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(MESHES)
    _format_axes(ax, "Total time (ms)")
    ax.set_title("Blocked vs. Non-blocked Subdivision Time", fontweight="bold")
    ax.legend(frameon=False, prop={"weight": "bold"})
    fig.savefig(output_path, dpi=300)
    return fig


def plot_speedup(plt, output_path):
    valid_meshes = [mesh for mesh, speedup in zip(MESHES, SPEEDUP) if speedup is not None]
    valid_speedups = [speedup for speedup in SPEEDUP if speedup is not None]
    x = list(range(len(valid_meshes)))

    fig, ax = plt.subplots(figsize=(7.5, 5.0), constrained_layout=True)
    ax.plot(
        x,
        valid_speedups,
        marker="o",
        linewidth=2.2,
        markersize=6,
        color="#2ca02c",
    )

    for index, speedup in enumerate(valid_speedups):
        ax.text(
            index,
            speedup + 0.18,
            f"{speedup:.2f}x",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(valid_meshes)
    ax.set_ylim(0, max(valid_speedups) + 1.0)
    _format_axes(ax, "Speedup over non-blocked baseline")
    ax.set_title("Performance Speedup of Blocked Subdivision", fontweight="bold")
    fig.savefig(output_path, dpi=300)
    return fig


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot blocked and non-blocked subdivision timing comparison."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output") / "plots",
        help="Directory for generated figures.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display figures after saving them.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plt = _require_matplotlib()
    plt.rcParams.update(
        {
            "font.weight": "bold",
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
        }
    )
    time_path = args.output_dir / "blocked_vs_non_blocked_time.png"
    speedup_path = args.output_dir / "blocked_vs_non_blocked_speedup.png"

    plot_total_time(plt, time_path)
    plot_speedup(plt, speedup_path)

    print(f"Saved: {time_path}")
    print(f"Saved: {speedup_path}")

    if args.show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
