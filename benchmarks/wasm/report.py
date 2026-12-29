"""Report warm WebAssembly timings for the fixed list of transforms."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

FIELDS = ("n", "kind", "p", "sign", "colo", "block")
WORKER = ("whatthefft", "pocketfft", "fftw_estimate")
TIMING = ("cpu_high_ms", "cpu_low_ms", "high_reps", "low_reps")


def require(value, reason):
    if not value:
        raise ValueError(reason)


def collect(trace, requests, output):
    """Only keep matched high/low CPU counters, lengths and timing metadata."""
    times = {}
    with trace.open() as stream:
        for line in stream:
            event = json.loads(line)
            label = event.get("label")
            if label and event["outcome"] == "ok":
                require(label.startswith("bench"), "unexpected preview log entry")
                index = int(label[5:])
                require(index not in times, "repeated request in trace")
                times[index] = event["cpuTime"]
    expected = {(i, arm) for i in range(len(WORKER)) for arm in ("high", "low")}
    attempts = defaultdict(list)
    ids = set()
    with requests.open() as stream:
        for line in stream:
            row = json.loads(line)
            index = row["id"]
            require(index not in ids, "repeated request id")
            ids.add(index)
            if row["block"] >= 0:
                key = tuple(row[k] for k in (*FIELDS[:4], "block"))
                attempts[key].append(row)
    with output.open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow([*FIELDS, *(f"{v}_{k}" for v in WORKER for k in TIMING)])
        for key, calls in attempts.items():
            # Each retry appends six fresh requests. Keep only the final
            # warmed attempt, so counters from different retries never mix.
            if len(calls) % len(expected):
                continue
            final = calls[-len(expected) :]
            group = {(r["v"], r["arm"]): r for r in final}
            require(group.keys() == expected, "invalid block composition")
            if any(r["id"] not in times or r["changed"] for r in final):
                continue
            if len({(r["isolate"], r["colo"]) for r in final}) != 1:
                continue
            values = []
            for i in range(len(WORKER)):
                high, low = group[i, "high"], group[i, "low"]
                values.extend(
                    (times[high["id"]], times[low["id"]], high["reps"], low["reps"])
                )
            writer.writerow([*key[:4], final[0]["colo"], key[-1], *values])


def cases():
    items = (Path(__file__).parent / "cases.txt").read_text().splitlines()
    return [(op, int(n)) for op, n in map(str.split, items)]


def label(row):
    n, kind, p, sign = [int(row[k]) for k in FIELDS[:4]]
    require(p in (4, 8) and sign in (-1, 1), "invalid format")
    require(
        kind == 0 or (kind == 1 and sign < 0) or (kind == 2 and sign > 0),
        "invalid direction",
    )
    return ("i" if sign > 0 else "") + (
        "r" + str(8 * p) if kind else "c" + str(16 * p)
    ), n


def average(x):
    return np.exp(np.log(x).mean(axis=0))


def worker(path, output):
    data = defaultdict(dict)
    locations = set()
    with path.open() as stream:
        for row in csv.DictReader(stream):
            key = label(row)
            block = int(row["block"])
            require(block not in data[key] and block >= 0, "repeated or invalid block")
            require(row["colo"], "missing ingress location")
            locations.add(row["colo"])
            costs = []
            for v in WORKER:
                high, low, reps, base = [int(row[f"{v}_{k}"]) for k in TIMING]
                require(high >= 0 and low >= 0 and reps > base > 0, "invalid timing")
                costs.append(1e6 * (high - low) / (reps - base))
            data[key][block] = costs
    require(set(data) == set(cases()), "expected the complete grid")
    require(
        len(locations) == 1, "split data by ingress location before combining samples"
    )
    rng = np.random.default_rng(189112308)
    all_ratios = []
    uncertainty = []
    with output.open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "op",
                "n",
                "blocks",
                *[f"{k}_ns" for k in WORKER],
                "ratio",
                "lower95",
                "upper95",
            ]
        )
        for key in cases():
            samples = np.array(list(data[key].values()))
            count = len(samples)
            require(count >= 10, f"insufficient paired timings for {key}")
            means = samples.mean(axis=0)
            require(np.all(means > 0), f"nonpositive average time for {key}")
            boot = samples[rng.integers(count, size=(20000, count))].mean(axis=1)
            # Keep individual negative differences in the samples. The
            # log-ratio computation needs a positive aggregate estimate.
            boot = np.maximum(1e-6, boot)
            ratio = means[0] / np.r_[means[1:], means[1:].min()]
            draws = boot[:, 0:1] / np.c_[boot[:, 1:], boot[:, 1:].min(axis=1)]
            all_ratios.append(ratio)
            uncertainty.append(draws)
            lo, hi = np.quantile(draws[:, -1], [0.025, 0.975])
            writer.writerow(
                [
                    *key,
                    count,
                    *[f"{v:.4f}" for v in means],
                    *[f"{v:.7f}" for v in (ratio[-1], lo, hi)],
                ]
            )
    r = np.array(all_ratios)
    u = np.array(uncertainty)
    print(
        "Ingress", *locations, "cases", len(r), "blocks", sum(map(len, data.values()))
    )
    for j, name in enumerate((*WORKER[1:], "fastest")):
        lo, hi = np.quantile(1 - average(u[:, :, j]), [0.025, 0.975])
        supported = (np.quantile(u[:, :, j], 0.975, axis=1) < 1).sum()
        print(
            f"{name}  {(r[:, j] < 1).sum()}/{len(r)} wins, {supported} with the interval below 1, {1 - average(r[:, j]):.2%} saved [{lo:.2%}, {hi:.2%}]"
        )


def node_run(path):
    engines = ["whatthefft", "measure", "estimate", "pocketfft"]
    times = defaultdict(list)
    orders = {}
    with path.open() as stream:
        table = csv.DictReader(stream)
        if "baseline_ns" in table.fieldnames:
            engines.append("baseline")
        for row in table:
            key = row["op"], int(row["n"])
            block, reps = int(row["block"]), int(row["reps"])
            require(block == len(times[key]) and reps > 0, "missing or repeated block")
            order = row["order"]
            require(
                sorted(order) == [str(i) for i in range(len(engines))], "invalid order"
            )
            if block % 2:
                require(orders[key] == order[::-1], "expected reversed order")
            orders[key] = order
            elapsed = np.array([int(row[v + "_ns"]) for v in engines])
            require(np.all(elapsed > 0), "nonpositive block time")
            times[key].append(elapsed[0] / elapsed[1:])
    require(list(times) == cases(), "expected the complete ordered case list")
    sizes = {len(rows) for rows in times.values()}
    require(len(sizes) == 1 and next(iter(sizes)) % 2 == 0, "invalid block counts")
    return engines[1:], np.median(list(times.values()), axis=1), sizes.pop()


def node(paths, output):
    results = [node_run(path) for path in paths]
    peers, _, blocks = results[0]
    require(
        all(labels == peers and n == blocks for labels, _, n in results),
        "cannot combine runs with different engines or block counts",
    )
    # The previous WhatTheFFT build is a control. The competing choices
    # for fastest reference are both FFTW planners and PocketFFT.
    ratios = np.median([r for _, r, _ in results], axis=0)
    ratios = np.c_[ratios, ratios[:, :3].max(axis=1)]
    print(len(paths), "runs of", blocks, "blocks per case")
    for key, r in zip((*peers, "fastest"), ratios.T):
        print(f"{key}  {sum(r < 1)}/{len(r)} wins, {1 - average(r):.2%} saved")
    if output:
        with output.open("w") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["op", "n", *peers, "fastest"])
            for case, row in zip(cases(), ratios):
                w.writerow([*case, *[f"{v:.8f}" for v in row]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="action", required=True)
    sub = cmd.add_parser("collect")
    sub.add_argument("trace", type=Path)
    sub.add_argument("requests", type=Path)
    sub.add_argument("output", type=Path)
    sub = cmd.add_parser("worker")
    sub.add_argument("timings", type=Path)
    sub.add_argument("output", type=Path)
    sub = cmd.add_parser("node")
    sub.add_argument("runs", type=Path, nargs="+")
    sub.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "node":
        node(args.runs, args.output)
    elif args.action == "worker":
        worker(args.timings, args.output)
    else:
        collect(args.trace, args.requests, args.output)
