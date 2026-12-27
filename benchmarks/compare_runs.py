"""Compare two complete scorecards on the same regression cases."""

import argparse
from pathlib import Path
from statistics import geometric_mean

import report


def ratios(root):
    selected = report.lengths(root)
    data = report.native(root, selected)
    result = {}
    for vendor, name in zip(
        (*report.VENDORS, None), ("FFTW", "MKL", "PocketFFT", "All three"), strict=True
    ):
        result[name] = {
            (suite, r["kind"], int(r["n"]), int(r["batch"])): (
                float(r["vs_" + vendor]) if vendor else r["best"]
            )
            for suite, rows in data.items()
            for r in rows
        }
    workloads = report.hosts(root, selected)
    for key, name in report.HOSTS.items():
        table = result[name] = {}
        for (suite, host), rows in workloads.items():
            if key != host:
                continue
            extra = [n for n in selected if n < 1024] if suite == "validation" else []
            fields, _ = report.cases(host, extra)
            for row in rows:
                case = (suite, *[row[v] for v in fields.split()])
                if case in table:
                    raise ValueError(f"Duplicate {host} {case}")
                table[case] = row["ratio"]
    result["Host workloads"] = {
        (name, *key): v
        for name in report.HOSTS.values()
        for key, v in result[name].items()
    }
    return result


def compare(before, after):
    for label, values in before.items():
        report.check(label, list(values), list(after[label]))
        new = [after[label][k] for k in values]
        old = list(values.values())
        gained = sum(x >= 1 > y for x, y in zip(old, new, strict=True))
        lost = sum(x < 1 <= y for x, y in zip(old, new, strict=True))
        yield label, old, new, gained, lost


def summary(rows):
    print("# Same-case benchmark changes\n")
    print(
        "Each cell gives wins / cases and geometric mean time saved against the named reference in that run. A new win crosses from a time ratio of at least one to below one. A lost win crosses in the other direction. The 5% band helps identify changes close to parity.\n"
    )
    print("| Reference | Earlier | Later | New wins | Lost wins | Later 5% band |")
    print("|---|---:|---:|---:|---:|---:|")
    for label, old, new, gained, lost in rows:
        print(
            f"| {label} | {report.cell(old)} | {report.cell(new)} | {gained} | {lost} | {report.band(new)} |"
        )
    print(
        "\nThe band lists counts more than 5% faster, within 5%, and more than 5% slower. “All three” uses the worst paired ratio in each standalone case. Host workloads count cases equally, so the aggregate depends on how many operations each project contributes. The results cover the specific CPU paths tested. Timing noise and FFTW plan selection can change a win to a loss or vice versa.\n"
    )
    print("## Remaining standalone losses\n")
    print("| Format | Length | Batch | Best paired opponent | Extra time |")
    print("|---|---:|---:|---|---:|")


def losses(data):
    vendors = ("FFTW", "MKL", "PocketFFT")
    cases = sorted(data["All three"].items(), key=lambda kv: (-kv[1], kv[0]))
    for key, value in cases:
        if value < 1:
            break
        _, kind, n, batch = key
        opponent = max(vendors, key=lambda x: data[x][key])
        print(f"| {kind} | {n:,} | {batch} | {opponent} | {value - 1:.1%} |")
    print("\n## Remaining host losses\n")
    print("| Project | Workload | Extra time |")
    print("|---|---|---:|")
    for key, value in sorted(
        data["Host workloads"].items(), key=lambda kv: (-kv[1], kv[0])
    ):
        if value < 1:
            break
        name, group, *case = key
        host = next(k for k, v in report.HOSTS.items() if v == name)
        fields, _ = report.cases(host, [])
        description = ", ".join(
            f"{key}={v}" for key, v in zip(fields.split(), case, strict=True)
        )
        print(f"| {name} | {group} · {description} | {value - 1:.1%} |")


def metadata(root):
    machines, revisions, libraries = set(), set(), set()
    for path in (root / "native").glob("*/*.csv"):
        with path.open() as f:
            for line in f:
                if not line.startswith("#"):
                    break
                if line.startswith("# CPU "):
                    machines.add(line.strip().split(maxsplit=3)[-1])
                elif line.startswith("# WhatTheFFT "):
                    revisions.add(line.split()[-1])
                elif line.strip().endswith(" libwhatthefft.so"):
                    libraries.add(line.split()[1])
    if len(machines) != 1 or len(revisions) != 1 or len(libraries) != 1:
        raise ValueError(
            f"Expected one CPU, revision and shared library per run in {root}"
        )
    return machines.pop(), revisions.pop()[:8]


def figure(rows, destination, cpu, builds):
    import matplotlib as mpl
    from matplotlib import pyplot as plt

    colors = ("#61758C", "#006E64")
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig = plt.figure(figsize=(11, 6.25), facecolor="white")
    ink = "#12283B"
    fig.text(
        0.045,
        0.93,
        "WhatTheFFT   /   Repeated CPU transforms",
        weight="bold",
        color=ink,
        size=19,
    )
    fig.text(
        0.045,
        0.872,
        f"{cpu}   ·   One worker per plan   ·   Lower runtime wins",
        color="#405C73",
        size=11,
    )
    axes = [fig.add_axes([x, 0.23, 0.335, 0.515]) for x in (0.184, 0.62)]
    for idx, ax in enumerate(axes):
        ax.set_ylim(-0.5, 4.5)
        if idx == 0:
            ax.set_xlim(0, 114)
        else:
            savings = [
                100 * (1 - geometric_mean(vals)) for row in rows for vals in row[1:3]
            ]
            ax.set_xlim(min(0, min(savings) - 2), max(88, max(savings) + 16))
        ax.set_title(
            ["Cases won (%)", "Geometric mean time saved (%)"][idx],
            loc="left",
            fontsize=12,
            fontweight="bold",
            color=ink,
            pad=14,
        )
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_yticks(range(5), [r[0] for r in rows[::-1]] if idx == 0 else [""] * 5)
        ax.set_xticks(
            range(
                20 * int(ax.get_xlim()[0] / 20),
                101 if idx == 0 else int(ax.get_xlim()[1]),
                20,
            )
        )
        ax.tick_params(axis="both", length=0, colors=ink, labelsize=10, pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.35, color="#AEC1CE", linewidth=0.75)
        for j, (_, old, new, _, _) in enumerate(rows[::-1]):
            for k, vals in enumerate((old, new)):
                fraction = (
                    sum(v < 1 for v in vals) / len(vals)
                    if idx == 0
                    else 1 - geometric_mean(vals)
                )
                y = j + (0.155 if k == 0 else -0.155)
                ax.barh(y, 100 * fraction, 0.24, color=colors[k])
                ax.text(
                    100 * fraction + 1.65,
                    y,
                    f"{100 * fraction:.1f}",
                    color=colors[k],
                    weight="bold",
                    size=9,
                    va="center",
                )
    for x, label, c in zip([0.045, 0.36], builds, colors, strict=True):
        fig.text(x, 0.104, "■  " + label, color=c, weight="bold", size=11)
    fig.text(
        0.045,
        0.044,
        f"{len(rows[0][1])} standalone cases   ·   All three uses the fastest opponent per case   ·   {len(rows[-1][1])} host cases across ten projects",
        color="#405C73",
        size=10,
    )
    fig.savefig(destination, dpi=165, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("earlier", type=Path)
    parser.add_argument("later", type=Path)
    parser.add_argument(
        "--figure", type=Path, help="Optional PNG chart, requires matplotlib"
    )
    args = parser.parse_args()
    cpu, first = metadata(args.earlier)
    other_cpu, second = metadata(args.later)
    if cpu != other_cpu:
        raise ValueError("Run both benchmarks on the same CPU model")
    before, after = ratios(args.earlier), ratios(args.later)
    rows = list(compare(before, after))
    summary(rows)
    losses(after)
    if args.figure:
        figure(
            rows[:4] + rows[-1:],
            args.figure,
            cpu,
            (f"Earlier  {first}", f"Later  {second}"),
        )


if __name__ == "__main__":
    main()
