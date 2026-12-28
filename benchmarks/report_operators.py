"""Summarize a complete public adapter sweep, retaining slow cases."""

import argparse
from collections import defaultdict
import csv
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

from operators import COLUMNS, cases


def key(case):
    return (
        case.host,
        case.family,
        case.op,
        str(case.precision),
        str(case.shape[0]),
        "x".join(map(str, case.shape[1:])),
        case.parameter,
    )


def read(path, seed=None):
    with path.open(newline="") as fp:
        source = csv.DictReader(fp)
        if source.fieldnames != list(COLUMNS):
            raise ValueError("unexpected operators CSV header")
        rows = list(source)
    expected = [key(case) for case in cases(seed)]
    actual = [tuple(r[c] for c in COLUMNS[:7]) for r in rows]
    if sorted(actual) != sorted(expected) or len(set(actual)) != len(actual):
        raise ValueError("expected one timing for each benchmark case")
    blocks = int(rows[0]["blocks"])
    if blocks % 2 or blocks < 2:
        raise ValueError("an even block count of at least two is required")
    for r in rows:
        if int(r["blocks"]) != blocks or not 0 <= int(r["faster_blocks"]) <= blocks:
            raise ValueError("inconsistent timing block counts")
        if int(r["native_calls"]) < 1 or int(r["repetitions"]) < 1:
            raise ValueError("missing native dispatch or timing repetitions")
        for cell in ("stock_us", "adapter_us", "ratio"):
            if not 0 < float(r[cell]) < float("inf"):
                raise ValueError("invalid timing")
        err = float(r["relative_l2"])
        if not isfinite(err) or not 0 <= err < (
            3e-5 if r["precision"] == "32" else 2e-11
        ):
            raise ValueError("invalid relative error")
    return rows


def verify_samples(path, rows):
    """Reconstruct each summary from all paired blocks in measurement order."""
    with path.open(newline="") as stream:
        data = csv.reader(stream)
        if next(data, None) != ["case", "block", "stock_ns", "adapter_ns"]:
            raise ValueError("unexpected sample header")
        for i, r in enumerate(rows):
            stock, adapter, ratios = [], [], []
            for j in range(int(r["blocks"])):
                case, block, a, b = map(int, next(data, []))
                if (case, block) != (i, j) or min(a, b) <= 0:
                    raise ValueError("missing, reordered or invalid timing block")
                stock.append(a)
                adapter.append(b)
                ratios.append(b / a)
            for times, field in ((stock, "stock_us"), (adapter, "adapter_us")):
                us = median(times) / int(r["repetitions"]) / 1000
                if not isclose(us, float(r[field]), rel_tol=0, abs_tol=5.01e-6):
                    raise ValueError("incorrect median runtime")
            if not isclose(
                median(ratios), float(r["ratio"]), rel_tol=0, abs_tol=5.01e-9
            ):
                raise ValueError("incorrect paired time ratio")
            if sum(q < 1 for q in ratios) != int(r["faster_blocks"]):
                raise ValueError("incorrect number of winning blocks")
        if next(data, None) is not None:
            raise ValueError("extra timing blocks")


def compare(rows, before):
    print("## Change from the previous build\n")
    print(
        "Each build is compared to its own stock measurements. The last column gives the relative reduction in the adapter-to-stock ratio.\n"
    )
    print(
        "| Scope | Previous wins | Current wins | Previous time saved | Current time saved | Reduction |"
    )
    print("|---|---:|---:|---:|---:|---:|")

    def group(label, select):
        def summarize(results):
            times = [float(r["ratio"]) for r in results if select(r)]
            return f"{sum(t < 1 for t in times)}/{len(times)}", geometric_mean(times)

        oldwins, old = summarize(before)
        wins, current = summarize(rows)
        print(
            f"| {label} | {oldwins} | {wins} | {1 - old:+.1%} | {1 - current:+.1%} | {1 - current / old:+.1%} |"
        )

    for h, label in (("scipy", "SciPy"), ("torch", "PyTorch CPU")):
        group(label, lambda r: r["host"] == h)
        for family in dict.fromkeys(r["family"] for r in rows if r["host"] == h):
            group(
                f"{label} {family}", lambda r: r["host"] == h and r["family"] == family
            )
    group("**All cases**", lambda r: True)
    print()


def row(label, rows):
    ratios = [float(r["ratio"]) for r in rows]
    mean = geometric_mean(ratios)
    wins = sum(q < 1 for q in ratios)
    fast = sum(q < 0.95 for q in ratios)
    slow = sum(q > 1.05 for q in ratios)
    flat = len(rows) - fast - slow
    print(
        f"| {label} | {wins}/{len(rows)} | {1 - mean:+.1%} | {1 / mean:.2f}× | {fast} / {flat} / {slow} |"
    )


def table(rows, field):
    groups = defaultdict(list)
    for r in rows:
        groups[r[field]].append(r)
    print("| Operation | Wins | Time saved | Speedup | 5% band |")
    print("|---|---:|---:|---:|---:|")
    for name, group in groups.items():
        row(name, group)
    row("**All cases**", rows)


def report(rows, before=None, seed=None):
    print("# SciPy and PyTorch adapter timings\n")
    print(
        "Each case compares a stock CPU call to the same call with WhatTheFFT enabled. "
        "The geometric mean gives each case equal weight. Negative time saved means the adapter took longer. "
        "The 5% band counts faster by more than 5%, within 5% and slower by more than 5%.\n"
    )
    if seed is not None:
        print(f"Additional shapes and explicit normalization, seed `{seed}`.\n")
    if before is not None:
        compare(rows, before)
    print("## Across both adapters\n")
    table(rows, "host")
    print()
    for host, label in [("scipy", "SciPy"), ("torch", "PyTorch CPU")]:
        group = [r for r in rows if r["host"] == host]
        print(f"## {label}\n")
        table(group, "family")
        print("\n### Individual operations\n")
        table(group, "op")
        slower = [r for r in group if float(r["ratio"]) > 1]
        if not slower:
            print("\nNo slower median ratios in this group.\n")
            continue
        print("\n### Largest relative slowdowns\n")
        print(
            "| Operation | Bits per scalar | Batch | Shape | Parameter | Stock µs | Adapter µs | Time saved |"
        )
        print("|---|---:|---:|---|---|---:|---:|---:|")
        for r in sorted(slower, key=lambda r: -float(r["ratio"]))[:10]:
            print(
                f"| {r['op']} | {r['precision']} | {r['batch']} | {r['shape']} | {r['parameter']} | "
                f"{float(r['stock_us']):.2f} | {float(r['adapter_us']):.2f} | {1 - float(r['ratio']):+.1%} |"
            )
        print()
    print("## Output checks\n")
    print(
        f"All {len(rows)} cases executed at least one native transform. "
        "Before timing, compare shapes, dtypes and relative L2 errors, including tuple outputs. "
        "The largest relative errors by precision were\n"
    )
    for precision in ("32", "64"):
        worst = max(
            float(r["relative_l2"]) for r in rows if r["precision"] == precision
        )
        print(f"- {precision}-bit scalars {worst:.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--before-samples", type=Path)
    args = parser.parse_args()
    if args.before_samples and not args.before:
        parser.error("--before-samples requires --before")
    rows = read(args.csv, args.seed)
    if args.samples:
        verify_samples(args.samples, rows)
    before = read(args.before, args.seed) if args.before else None
    if args.before_samples:
        verify_samples(args.before_samples, before)
    report(rows, before, args.seed)
