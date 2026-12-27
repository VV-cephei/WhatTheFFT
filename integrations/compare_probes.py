"""Run two matching host probes and check the full output of every captured case."""

import argparse
import csv
import os
import statistics
import subprocess
import sys
import tempfile
from io import StringIO
from pathlib import Path

import numpy as np


def records(path):
    with path.open("rb") as f:
        while True:
            header = np.fromfile(f, dtype=np.uint64, count=2)
            if header.size == 0:
                return
            width, n = map(int, header)
            x = np.fromfile(f, dtype={4: "f4", 8: "f8"}[width], count=n)
            if not n or n != x.size:
                raise ValueError("truncated output")
            yield x


def compare(a, b):
    worst = {4: 0.0, 8: 0.0}
    count = 0
    for x, y in zip(records(a), records(b), strict=True):
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError(f"shape/dtype mismatch at {count}")
        width = x.itemsize
        ref = x.astype(np.float64)
        err = np.linalg.norm(y - ref) / max(np.linalg.norm(ref), 1e-30)
        if not err < {4: 2e-5, 8: 2e-11}[width]:
            raise ValueError(f"output {count}: relative error {err:g}")
        worst[width] = max(worst[width], float(err))
        count += 1
    if count == 0:
        raise ValueError("probe did not capture results")
    print(
        f"{count} arrays match, worst relative L2 f32={worst[4]:.4g} f64={worst[8]:.4g}",
        file=sys.stderr,
    )


def measure(exe, dump):
    env = os.environ.copy()
    env.pop("WTFFT_DUMP", None)
    if dump:
        env["WTFFT_DUMP"] = str(dump)
    proc = subprocess.run(
        [str(exe.resolve())], check=True, text=True, stdout=subprocess.PIPE, env=env
    )
    rows = {}
    for row in csv.DictReader(StringIO(proc.stdout)):
        ns = float(row.pop("median_ns"))
        key = tuple((k, v) for k, v in row.items() if not k.startswith("roundtrip"))
        if key in rows or not np.isfinite(ns) or ns <= 0:
            raise ValueError(f"invalid or duplicate timing {key}")
        rows[key] = ns
    if not rows:
        raise ValueError("no timings")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stock", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--pairs", type=int, default=4)
    args = p.parse_args()
    if args.pairs < 1:
        p.error("expected at least one pair")
    results = [[], []]
    with tempfile.TemporaryDirectory() as folder:
        dumps = [Path(folder) / k for k in ("stock", "candidate")]
        for i in range(args.pairs):
            for j in range(2) if i % 2 == 0 else (1, 0):
                exe = (args.stock, args.candidate)[j]
                results[j].append(measure(exe, dumps[j] if i == 0 else None))
                if results[j][-1].keys() != results[0][0].keys():
                    raise ValueError("cases differ")
            if i == 0:
                compare(*dumps)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    keys = results[0][0]
    writer.writerow(
        [k for k, _ in next(iter(keys))]
        + ["pairs", "stock_ns", "wtfft_ns", "paired_ratio"]
    )
    for key in keys:
        a, b = ([r[key] for r in samples] for samples in results)
        ratio = statistics.median(y / x for x, y in zip(a, b))
        writer.writerow(
            [v for _, v in key]
            + [
                args.pairs,
                f"{statistics.median(a):.3f}",
                f"{statistics.median(b):.3f}",
                f"{ratio:.6f}",
            ]
        )


if __name__ == "__main__":
    main()
