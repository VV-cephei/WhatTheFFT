"""Show the standalone cases by transform length and paired speedup."""

import argparse
import math
from pathlib import Path
from statistics import geometric_mean

import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

import report

INK = "#112C41"
TEXT = "#40596B"
SERIES = {
    "Standard grid": ("s", "#275FA8"),
    "Additional sizes, one row": ("o", "#008573"),
    "Additional sizes, eight rows": ("^", "#7554AB"),
    "Tie or loss": ("x", "#BE431F"),
}


def group(row, grid):
    if row["best"] >= 1:
        return "Tie or loss"
    if grid == "standard":
        return "Standard grid"
    return (
        "Additional sizes, one row"
        if row["batch"] == "1"
        else "Additional sizes, eight rows"
    )


def plot(data, build, destination):
    ratios = [r["best"] for d in data.values() for rows in d.values() for r in rows]
    floor = min(-0.5, math.log2(1 / max(ratios)) - 0.1)
    ceiling = max(1.1, math.log2(1 / min(ratios)) + 0.1)
    height = 2.05 + 3.22 * len(data)
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig = plt.figure(figsize=(12, height), facecolor="white")

    def text(x, top, label, color=TEXT, size=10, weight="normal", align="left"):
        fig.text(
            x,
            1 - top / height,
            label,
            color=color,
            fontsize=size,
            weight=weight,
            va="center",
            ha=align,
        )

    text(0.05, 0.34, "WhatTheFFT   /   Speedup by transform length", INK, 19, "bold")
    text(
        0.05,
        0.71,
        f"{build['cpu']}    ·    One worker    ·    Reused plans    ·    Build {build['revision'][:8]}",
        size=11,
    )
    handles = [
        Line2D(
            [],
            [],
            marker=marker,
            label=name,
            linewidth=0,
            color=color,
            markersize=7,
            markeredgewidth=1.6 if marker == "x" else 0,
        )
        for name, (marker, color) in SERIES.items()
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.047, 1 - 1.07 / height),
        frameon=False,
        labelcolor=INK,
        ncols=4,
        columnspacing=2,
        handletextpad=0.42,
        borderaxespad=0,
    )
    for index, (direction, grids) in enumerate(data.items()):
        start = 1.49 + index * 3.22
        rows = [(grid, r) for grid, values in grids.items() for r in values]
        win = sum(r["best"] < 1 for _, r in rows)
        ratio = geometric_mean(r["best"] for _, r in rows)
        text(0.05, start, direction, INK, 13, "bold")
        text(
            0.967,
            start,
            f"{win} of {len(rows)} faster    ·    {1 / ratio:.2f}× geometric mean",
            INK,
            11,
            "bold",
            "right",
        )
        ax = fig.add_axes([0.082, 1 - (start + 2.75) / height, 0.88, 2.51 / height])
        ax.set_xlim(3.6, 22.4)
        ax.set_ylim(floor, ceiling)
        ticks = range(4, 23, 2)
        ax.set_xticks(list(ticks), [f"{1 << t:,}" for t in ticks])
        ys = [
            x
            for x in (0.125, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16)
            if floor + 0.015 < math.log2(x) < ceiling - 0.015
        ]
        ax.set_yticks([math.log2(x) for x in ys], [f"{x:g}×" for x in ys])
        ax.tick_params(length=0, pad=6, colors=TEXT, labelsize=9)
        ax.spines[:].set_visible(False)
        ax.axhspan(floor, 0, color="#FFF3EC", zorder=-2)
        ax.grid(True, color="#E1E8EF", linewidth=0.7, zorder=-1)
        ax.axhline(0, color="#6E8090", lw=1.05, zorder=1.5)
        for name, (marker, color) in SERIES.items():
            subset = [r for grid, r in rows if group(r, grid) == name]
            loss = marker == "x"
            ax.scatter(
                [math.log2(int(r["n"])) for r in subset],
                [-math.log2(r["best"]) for r in subset],
                s=32 if loss else 21,
                marker=marker,
                c=color,
                linewidths=1.45 if loss else 0.4,
                edgecolors=None if loss else "white",
                alpha=1 if loss else 0.78,
                zorder=3 if loss else 2,
            )
    text(
        0.05,
        height - 0.51,
        "Above 1× is faster than all three references. Each point uses the strongest paired result from FFTW, oneMKL and PocketFFT.",
        INK,
    )
    text(
        0.05,
        height - 0.24,
        "Both axes are logarithmic. Each grid covers real and complex transforms in single and double precision. Points can overlap.",
    )
    fig.savefig(destination, dpi=165, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--with-inverse", action="store_true")
    p.add_argument("--output", type=Path, default=Path("speedup.png"))
    args = p.parse_args()
    build = report.metadata(args.root)
    selected = report.lengths(args.root)
    data = {"Forward": report.native(args.root, selected)}
    if args.with_inverse:
        data["Inverse"] = report.native(args.root, selected, inverse=True)
    plot(data, build, args.output)


if __name__ == "__main__":
    main()
