"""Audit a complete run and print paired time ratios as a Markdown scorecard."""

import argparse
import csv
import math
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import geometric_mean

import accuracy_grid
import holdout

HOSTS = {
    "scipy": "SciPy",
    "torch": "PyTorch CPU",
    "ffmpeg": "FFmpeg",
    "gnuradio": "GNU Radio",
    "lammps": "LAMMPS",
    "opencv": "OpenCV",
    "juce": "JUCE",
    "flint": "FLINT d1c",
    "audacity": "Audacity",
    "blender": "Blender ocean",
}
KINDS = ("c128", "c64", "r64", "r32")
SUITES = ("standard", "validation")
VENDORS = ("fftw", "mkl", "pocketfft")
MIXED = (
    96,
    240,
    480,
    960,
    1000,
    1200,
    1536,
    3072,
    4800,
    11025,
    44100,
    48000,
    96000,
    1000000,
)
STANDARD = [2**i for i in range(4, 23)] + list(MIXED)
AUDIO = [2**i for i in range(6, 17)]


def read(path):
    with path.open() as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    if not rows or any(None in r or None in r.values() for r in rows):
        raise ValueError(f"{path} empty or malformed")
    return rows


def check(scope, actual, expected):
    left, right = Counter(actual), Counter(expected)
    if left != right:
        raise ValueError(
            f"{scope} missing {list((right - left).items())[:4]}, unexpected {list((left - right).items())[:4]}"
        )


def lengths(root):
    rows = read(root / "holdout.csv")
    values = {int(r["n"]): r["family"] for r in rows}
    if len(values) != 60 or len(rows) != 60 or len({r["seed"] for r in rows}) != 1:
        raise ValueError("Expected 60 distinct lengths and one seed")
    for row in rows:
        n, label = int(row["n"]), row["family"]
        limits = (int(row["min_inclusive"]), int(row["max_exclusive"]))
        if (
            limits not in zip(holdout.BANDS, holdout.BANDS[1:])
            or not limits[0] <= n < limits[1]
        ):
            raise ValueError(f"Invalid sampling band for length {n}")
        if (
            n in holdout.DEVELOPMENT
            or n <= 1
            or not n & (n - 1)
            or label != holdout.family(n)
        ):
            raise ValueError(f"Invalid holdout length {n}")
    for lo, hi in zip(holdout.BANDS, holdout.BANDS[1:]):
        check(
            (lo, hi),
            [f for n, f in values.items() if lo <= n < hi],
            list(holdout.FAMILIES) * 2,
        )
    return values


def metadata(root):
    """Check that all native CSVs describe one build and one set of references."""
    headers = set()
    for path in (root / "native").glob("*/*.csv"):
        fields = {}
        with path.open() as f:
            for line in f:
                if not line.startswith("# "):
                    break
                value = line[2:].strip()
                if value.startswith("CPU "):
                    fields["cpu"] = value.split(maxsplit=2)[-1]
                elif value.startswith("WhatTheFFT "):
                    fields["revision"] = value.split()[-1]
                elif value.endswith(" libwhatthefft.so"):
                    fields["library"] = value.split()[0]
                elif value.endswith(" pocketfft_hdronly.h"):
                    fields["pocketfft"] = value.split()[0]
                elif value.startswith("fftw-"):
                    fields["fftw"] = value
                elif value.startswith("Intel(R)"):
                    fields["mkl"] = value
                elif value.startswith("PocketFFT cache="):
                    fields["cache"] = value
        if len(fields) != 7:
            raise ValueError(f"Incomplete build and reference headers in {path}")
        headers.add(tuple(sorted(fields.items())))
    if len(headers) != 1:
        raise ValueError(
            f"Expected one CPU, revision, library and reference set in {root}"
        )
    return dict(headers.pop())


def accuracy(root, selected, inverse=False):
    path = root / ("accuracy-inverse.csv" if inverse else "accuracy.csv")
    data = read(path)
    check(
        path,
        [(r["kind"], int(r["n"]), r["pattern"], r["reference"]) for r in data],
        [
            (kind, n, pattern, "mpmath-80dps" if direct else "scipy-longdouble")
            for n, kind, direct, pattern in accuracy_grid.cases(selected, inverse)
        ],
    )
    for r in data:
        single = r["kind"].removeprefix("i") in ("c64", "r32")
        limit = 2e-5 if single else 2e-11
        if (
            not 0 <= float(r["relative_l2"]) < limit
            or not 0 <= float(r["absolute_rms"]) < math.inf
        ):
            raise ValueError(f"Invalid accuracy at {path}, {r['kind']} length {r['n']}")
    return data


def pos(x):
    v = float(x)
    if not 0 < v < math.inf:
        raise ValueError(f"Invalid timing {x}")
    return v


def native(root, selected, inverse=False):
    data = {}
    for suite in SUITES:
        rows = []
        for batch in [1] if suite == "standard" else [1, 8]:
            sizes = (
                STANDARD
                if suite == "standard"
                else [n for n in selected if batch == 1 or n < 16384]
            )
            for forward_kind in KINDS:
                kind = ("i" if inverse else "") + forward_kind
                f = root / "native" / suite / f"{kind}-b{batch}.csv"
                part = read(f)
                check(
                    f,
                    [(r["kind"], int(r["batch"]), int(r["n"])) for r in part],
                    product([kind], [batch], sizes),
                )
                for r in part:
                    n = int(r["n"])
                    if int(r["blocks"]) < 72 or int(r["trials"]) < (
                        16 if n <= 16384 else 5
                    ):
                        raise ValueError(f"Short run in {f}")
                    blocks = int(r["blocks"])
                    if blocks % 24 or int(r["reps"]) < 1:
                        raise ValueError(
                            f"Invalid timing block count or repetitions in {f}"
                        )
                    for key in ("whatthefft", *VENDORS):
                        pos(r[key + "_ns"])
                        if key != "fftw" and not 0 <= float(r[key + "_l2"]) < (
                            3.17e-5 if forward_kind in ("r32", "c64") else 1e-11
                        ):
                            raise ValueError(f"Numerical mismatch in {f}")
                    for key in VENDORS:
                        pos(r["vs_" + key])
                        if not 0 <= int(r["wins_" + key]) <= blocks:
                            raise ValueError(f"Invalid win count in {f}")
                    r["family"] = selected.get(
                        n, "mixed" if n in MIXED else "power of two"
                    )
                    r["best"] = max(float(r["vs_" + key]) for key in VENDORS)
                rows.extend(part)
        data[suite] = rows
    return data


def cases(host, extra):
    # Exact keys for each timed test. A duplicate cannot replace a missing row.
    if host in ("scipy", "torch"):
        if extra:
            jobs = [
                (task, ("2x3x35x" if task == "spectral-filter" else "32x") + str(n))
                for n in extra
                for task in (
                    "rfft",
                    "circular-conv",
                    "welch" if host == "scipy" else "spectral-filter",
                )
            ]
        else:
            jobs = [("rfft", "64x1024"), ("rfft", "64x8192"), ("fft", "1048576")]
            jobs += (
                [
                    ("fftconvolve", "131072"),
                    ("welch-1024", "131072"),
                    ("stft-2048", "131072"),
                ]
                if host == "scipy"
                else [("circular-conv", "8x65536"), ("spectral-filter", "8x4x128x128")]
            )
        prefix = "torch." if host == "torch" else ""
        return "host task shape dtype", [
            (
                host,
                task,
                shape,
                prefix
                + (
                    ("complex64", "complex128")
                    if task == "fft"
                    else ("float32", "float64")
                )[i],
            )
            for task, shape in jobs
            for i in (0, 1)
        ]
    if host == "gnuradio":
        return "kind n batch", product(
            ("c64", "r32"),
            extra or (256, 480, 1024, 2048, 4096, 8192, 16384, 65536),
            [1, 8],
        )
    if host == "opencv":
        dims = (
            [("2d", 63, n) for n in extra] + [("rows", 17, n) for n in extra]
            if extra
            else [("2d", n, n) for n in (64, 256, 480, 512, 1024)]
            + [("rows", 64, n) for n in (480, 1024, 4096)]
        )
        return "precision format axes height width", [
            (p, f, *shape)
            for p, f, shape in product(
                ("f32", "f64"), ("real-ccs", "real-full", "complex"), dims
            )
        ]
    if host == "lammps":
        grids = [45, 60, 75] if extra else [32, 64, 96]
        return "ranks grid steps", [(1, g, 20) for g in grids] + [(2, grids[1], 20)]
    if host == "ffmpeg":
        return "task rate impulse seconds", [
            (
                t,
                44100 if extra else 48000,
                0 if t == "afftdn" else (7919 if extra else 16384),
                60,
            )
            for t in ("afftdn", "afir-float", "afir-double")
        ]
    if host == "juce":
        return "task n", product(("c64", "r32-compact", "r32-full"), AUDIO)
    if host == "audacity":
        return "task n", product(("analysis", "synthesis"), AUDIO)
    if host == "flint":
        return "task n", product(
            ("forward", "inverse"),
            extra or [16, 64, 240, 256, 480, 1024, 4096, 8192, 16384, 65536],
        )
    if host == "blender":
        return "task n", product(
            ("c2r", "height", "all-fields"),
            extra or [64, 128, 256, 480, 512, 1024, 2048],
        )
    raise ValueError(host)


def hosts(root, selected):
    data = {}
    for suite in SUITES:
        folder = root / "hosts" / suite
        extra = [n for n in selected if n < 1024] if suite == "validation" else []
        for h in HOSTS:
            if extra and h in ("audacity", "juce"):
                continue
            files = (
                [folder / f"{h}.csv"]
                if h != "lammps"
                else [folder / f"lammps-{r}.csv" for r in (1, 2)]
            )
            part = [r for f in files for r in read(f)]
            fields, expected = cases(h, extra)
            check(
                (h, suite),
                [tuple(r[k] for k in fields.split()) for r in part],
                [tuple(map(str, row)) for row in expected],
            )
            minimum = {
                "scipy": 24,
                "torch": 24,
                "flint": 16,
                "ffmpeg": 12,
                "lammps": 6,
            }.get(h, 4)
            for r in part:
                if int(r.get("pairs", r.get("blocks", 0))) < minimum:
                    raise ValueError(f"Short run at {h}")
                for name, x in r.items():
                    if name.endswith(("_ns", "_ms", "_s")):
                        pos(x)
                    if (
                        name in ("relative_l2", "roundtrip_l2")
                        and not 0 <= float(x) < 2e-5
                    ):
                        raise ValueError(f"Invalid relative error at {h}")
                r["ratio"] = pos(r.get("paired_ratio", r.get("paired_loop_ratio")))
            data[suite, h] = part
    return data


def cell(v):
    if not v:
        return "—"
    return f"{sum(x < 1 for x in v)}/{len(v)} · {100 * (1 - geometric_mean(v)):+.1f}%"


def band(v):
    win = sum(x < 0.95 for x in v)
    loss = sum(x > 1.05 for x in v)
    return f"{win} / {len(v) - win - loss} / {loss}"


def summary(v):
    wins = sum(x < 1 for x in v)
    target = 98 * len(v) // 100 + 1
    return f"**{wins}/{len(v)} ({wins / len(v):.1%})**. Strictly over 98% requires {target} wins. The gap is {max(0, target - wins)}."


def print_native(data, inverse=False):
    def row(name, rows):
        all_ratios = [r["best"] for r in rows]
        print(
            "|",
            name,
            "|",
            " | ".join(cell([float(r["vs_" + k]) for r in rows]) for k in VENDORS),
            "|",
            cell(all_ratios),
            "|",
            band(all_ratios),
            "|",
        )

    a, b = data["standard"], data["validation"]
    direction = "inverse" if inverse else "forward"
    print(f"## Standalone {direction} transforms\n")
    print(
        "Wins against all three in the same case", summary([r["best"] for r in a + b])
    )
    print("\n| Cases | FFTW | MKL | PocketFFT | All three | 5% band |")
    print("|---|---:|---:|---:|---:|---:|")
    row("Standard", a)
    row("Additional sizes", b)
    row("**Total**", a + b)
    for kind in KINDS:
        k = ("i" if inverse else "") + kind
        row(k, [r for r in a + b if r["kind"] == k])
    print("\n| Additional sizes | FFTW | MKL | PocketFFT | All three | 5% band |")
    print("|---|---:|---:|---:|---:|---:|")
    for k in holdout.FAMILIES:
        row(k, [r for r in b if r["family"] == k])
    for batch in ("1", "8"):
        row("Batch " + batch, [r for r in b if r["batch"] == batch])
    print(
        "\nEach all-three ratio is the largest of the three paired median time ratios. The batch rows regroup the same cases.\n"
    )


def print_hosts(data):
    total = [r["ratio"] for part in data.values() for r in part]
    print("## Project workloads\n")
    print("Faster than the stock host path in", summary(total))
    print("\n| Tested path | Standard | Additional workloads | Combined | 5% band |")
    print("|---|---:|---:|---:|---:|")
    for h, name in HOSTS.items():
        a, b = ([r["ratio"] for r in data.get((suite, h), [])] for suite in SUITES)
        print(
            "|",
            name,
            "|",
            cell(a),
            "|",
            cell(b),
            "|",
            cell(a + b),
            "|",
            band(a + b),
            "|",
        )

    def wins(v):
        return f"{sum(x < 1 for x in v)}/{len(v)}"

    print(
        "| **Cases** |",
        " | ".join(
            wins(
                [
                    r["ratio"]
                    for (s, _), part in data.items()
                    if s == suite
                    for r in part
                ]
            )
            for suite in SUITES
        ),
        "|",
        wins(total),
        "|",
        band(total),
        "|",
    )
    print(
        "\nCase counts give more weight to hosts with more tested combinations. No overall project speedup is inferred. LAMMPS uses loop time. JUCE and Audacity require powers of two for these calls.\n"
    )


def print_accuracy(directions):
    print("## Independent accuracy checks\n")
    print("| Format | Checks | Maximum relative L2 | Maximum absolute RMS |")
    print("|---|---:|---:|---:|")
    for data in directions:
        for kind in sorted({r["kind"] for r in data}):
            rows = [r for r in data if r["kind"] == kind]
            rel = max(float(r["relative_l2"]) for r in rows)
            rms = max(float(r["absolute_rms"]) for r in rows)
            print(f"| {kind} | {len(rows)} | {rel:.4g} | {rms:.4g} |")
    print(
        "\nThe direct DFT uses 80 decimal digits. Larger cases use extended precision. The inverse accuracy check uses normalized results. Timing comparisons use unnormalized results.\n"
    )


def print_losses(directions, workloads):
    print("## Standalone ties and losses\n")
    print(
        "| Grid | Format | Length | Batch | Fastest reference | Extra time | Blocks won against it |"
    )
    print("|---|---|---:|---:|---|---:|---:|")
    labels = dict(zip(VENDORS, ("FFTW", "MKL", "PocketFFT")))
    for data in directions:
        for grid, rows in data.items():
            for r in sorted(rows, key=lambda row: -row["best"]):
                if r["best"] < 1:
                    break
                key = max(VENDORS, key=lambda v: float(r["vs_" + v]))
                wins = r["wins_" + key]
                print(
                    f"| {grid} | {r['kind']} | {int(r['n']):,} | {r['batch']} | {labels[key]} | {r['best'] - 1:.2%} | {wins}/{r['blocks']} |"
                )
    print(
        "\nThe fastest reference has the largest paired median time ratio in that case. A tie counts as a missed win.\n"
    )
    if workloads is None:
        return
    print("## Host ties and losses\n")
    print("| Project | Grid | Workload | Extra time |")
    print("|---|---|---|---:|")
    for (grid, host), rows in workloads.items():
        fields, _ = cases(host, [])
        for r in sorted(rows, key=lambda row: -row["ratio"]):
            if r["ratio"] < 1:
                break
            name = ", ".join(f"{f}={r[f]}" for f in fields.split())
            print(f"| {HOSTS[host]} | {grid} | {name} | {r['ratio'] - 1:.2%} |")
    print()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--native-only", action="store_true")
    p.add_argument(
        "--with-inverse",
        action="store_true",
        help="also validate and report the same grid of unnormalized inverse transforms",
    )
    p.add_argument(
        "--with-accuracy",
        action="store_true",
        help="require and audit the full independent numerical sweep through 2^22",
    )
    p.add_argument(
        "--list-losses",
        action="store_true",
        help="list ties and losses including the reference and block counts",
    )
    args = p.parse_args()
    metadata(args.root)
    selected = lengths(args.root)
    n = native(args.root, selected)
    inverse = native(args.root, selected, inverse=True) if args.with_inverse else None
    h = None if args.native_only else hosts(args.root, selected)
    directions = [n] if inverse is None else [n, inverse]
    checks = []
    if args.with_accuracy:
        checks.append(accuracy(args.root, selected))
        if args.with_inverse:
            checks.append(accuracy(args.root, selected, inverse=True))
    print("# CPU benchmark scorecard\n")
    print(
        "Cells give faster cases / tested cases and the percentage of time saved. Negative values mean slower execution. The 5% band counts faster by over 5% / within 5% / slower by over 5%. This sensitivity check does not imply statistical significance.\n"
    )
    if h:
        print_hosts(h)
    print_native(n)
    if inverse is not None:
        print_native(inverse, inverse=True)
    if checks:
        print_accuracy(checks)
    if args.list_losses:
        print_losses(directions, h)
    print(
        "Time saved is one minus the geometric mean of the paired ratios within each cell. Planning and allocation boundaries depend on the host. See the [measurement notes](README.md) for scope and limitations."
    )


if __name__ == "__main__":
    main()
