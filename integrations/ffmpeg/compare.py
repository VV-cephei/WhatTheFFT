"""Compare stock and opt-in FFmpeg filters on identical synthetic PCM."""

import argparse
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

import numpy as np


def run(executable, folder, task, verify, rate):
    inputs = ["-f", "f32le", "-ar", str(rate), "-ac", "1", "-i"]
    args = [
        str(executable),
        "-nostdin",
        "-hide_banner",
        "-nostats",
        "-loglevel",
        "debug" if verify else "error",
        "-filter_threads",
        "1",
        "-filter_complex_threads",
        "1",
    ]
    args += inputs + [str(folder / "input.f32")]
    if task == "afftdn":
        args += ["-af", "afftdn"]
    else:
        args += inputs + [str(folder / "ir.f32")]
        args += [
            "-filter_complex",
            "[0:a][1:a]afir=minp=2048:maxp=2048:precision=" + task,
        ]
    args += [
        "-threads",
        "1",
        "-c:a",
        "pcm_f32le",
        "-f",
        "f32le" if verify else "null",
        "pipe:1",
    ]
    start = time.perf_counter_ns()
    p = subprocess.run(args, capture_output=True)
    elapsed = (time.perf_counter_ns() - start) / 1e6
    log = p.stderr.decode(errors="replace")
    if p.returncode:
        raise RuntimeError(log[-2500:])
    if verify:
        return np.frombuffer(p.stdout, "<f4"), "whatthefft_rdft" in log
    return elapsed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stock", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--pairs", type=int, default=12)
    p.add_argument("--seconds", type=int, default=60)
    p.add_argument("--rate", type=int, default=48000)
    p.add_argument("--impulse", type=int, default=16384)
    args = p.parse_args()
    if (
        args.pairs < 2
        or args.pairs % 2
        or min(args.seconds, args.impulse) < 1
        or args.rate < 8000
    ):
        p.error("use an even number of pairs and positive duration")
    bins = [args.stock, args.candidate]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        rng = np.random.default_rng(2718)
        x = rng.normal(0, 0.04, args.rate * args.seconds).astype("<f4")
        x.reshape(-1, args.rate)[:, : args.rate // 4] *= 0.02
        x.tofile(folder / "input.f32")
        impulse = rng.normal(size=args.impulse) * np.exp(
            -np.arange(args.impulse) / 1900
        )
        (impulse / np.linalg.norm(impulse)).astype("<f4").tofile(folder / "ir.f32")
        print(
            "task,rate,impulse,seconds,pairs,stock_ms,wtfft_ms,paired_ratio,relative_l2",
            flush=True,
        )
        for task in ("afftdn", "float", "double"):
            a, old = run(bins[0], folder, task, True, args.rate)
            b, new = run(bins[1], folder, task, True, args.rate)
            if old or not new or not len(a) or a.shape != b.shape:
                raise RuntimeError(
                    f"{task} dispatch or shape mismatch: {old}, {new}, {a.shape}, {b.shape}"
                )
            error = np.linalg.norm(a.astype(float) - b) / np.linalg.norm(
                a.astype(float)
            )
            if not error < 2e-5:
                raise ArithmeticError(f"{task} relative L2 error {error}")
            times = [[], []]
            for i in range(args.pairs):
                for j in (0, 1) if i % 2 == 0 else (1, 0):
                    times[j].append(run(bins[j], folder, task, False, args.rate))
            ratio = statistics.median(y / x for x, y in zip(*times))
            print(
                task if task == "afftdn" else "afir-" + task,
                args.rate,
                0 if task == "afftdn" else args.impulse,
                args.seconds,
                args.pairs,
                *[round(statistics.median(t), 4) for t in times],
                round(ratio, 5),
                format(error, ".5g"),
                sep=",",
                flush=True,
            )


if __name__ == "__main__":
    main()
