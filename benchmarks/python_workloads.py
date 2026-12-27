"""Time complete CPU operations through the public SciPy and PyTorch adapters."""

import argparse
import csv
import platform
import statistics
from pathlib import Path
import sys
from contextlib import nullcontext
from time import perf_counter_ns

import numpy as np


def compare(label, workload, x, run, scope, check, blocks):
    with nullcontext():
        expected = run()
    with scope():
        result = run()
    error = check(result, expected)
    pair = [[], []]
    modes = [nullcontext, scope]
    reps = None
    for i in range(-2, blocks):
        for side in (i % 2, 1 - i % 2):
            with modes[side]():
                start = perf_counter_ns()
                for _ in range(reps or 1):
                    run()
                elapsed = (perf_counter_ns() - start) / (reps or 1)
            if i >= 0:
                pair[side].append(elapsed / 1e6)
        if i == -1:
            reps = max(1, min(100, round(5e6 / max(1, elapsed))))
    ratio = statistics.median(b / a for a, b in zip(*pair))
    print_row(
        [
            label,
            workload,
            "x".join(map(str, x.shape)),
            str(x.dtype),
            blocks,
            reps,
            *[round(statistics.median(t), 6) for t in pair],
            round(ratio, 5),
            format(error, ".4g"),
        ]
    )


def print_row(row):
    csv.writer(sys.stdout, lineterminator="\n").writerow(row)
    sys.stdout.flush()


def scipy_cases(blocks, lengths):
    import scipy
    from scipy import fft, signal
    from whatthefft import scipy_backend

    print(f"# SciPy {scipy.__version__}, default CPU backend")
    rng = np.random.default_rng(2026)

    def scope():
        return fft.set_backend(scipy_backend, only=True)

    def check(a, b):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("output shape or dtype mismatch")
        rel = np.linalg.norm((a - b).ravel()) / np.linalg.norm(b.ravel())
        if not rel < (2e-5 if b.real.dtype == np.float32 else 1e-11):
            raise ArithmeticError(f"relative L2 error {rel:g}")
        return rel

    for typ in (np.float32, np.float64):
        if lengths:
            for n in lengths:
                x = rng.normal(size=(32, n)).astype(typ)
                h = fft.rfft(rng.normal(size=n).astype(typ))
                compare("scipy", "rfft", x, lambda: fft.rfft(x), scope, check, blocks)
                compare(
                    "scipy",
                    "circular-conv",
                    x,
                    lambda: fft.irfft(fft.rfft(x) * h, n=n),
                    scope,
                    check,
                    blocks,
                )
                compare(
                    "scipy",
                    "welch",
                    x,
                    lambda: signal.welch(x.ravel(), fs=48000, nperseg=n)[1],
                    scope,
                    check,
                    blocks,
                )
            continue
        x = rng.normal(size=2**17).astype(typ)
        kernel = rng.normal(size=1024).astype(typ)
        for name, fn in [
            ("fftconvolve", lambda: signal.fftconvolve(x, kernel, mode="same")),
            ("welch-1024", lambda: signal.welch(x, fs=48000, nperseg=1024)[1]),
            ("stft-2048", lambda: signal.stft(x, fs=48000, nperseg=2048)[2]),
        ]:
            compare("scipy", name, x, fn, scope, check, blocks)
        for n in (1024, 8192):
            rows = rng.normal(size=(64, n)).astype(typ)
            compare("scipy", "rfft", rows, lambda: fft.rfft(rows), scope, check, blocks)
        c = (rng.normal(size=2**20) + 1j * rng.normal(size=2**20)).astype(
            np.complex64 if typ == np.float32 else np.complex128
        )
        compare("scipy", "fft", c, lambda: fft.fft(c), scope, check, blocks)


def torch_cases(blocks, lengths):
    import torch
    from whatthefft.torch_backend import WhatTheFFT

    print(
        f"# PyTorch {torch.__version__}, MKL available {torch.backends.mkl.is_available()}"
    )
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(70)

    def scope():
        return WhatTheFFT(strict=True)

    def check(a, b):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("output shape or dtype mismatch")
        rel = float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b))
        if not rel < (2e-5 if b.real.dtype == torch.float32 else 1e-11):
            raise ArithmeticError(f"relative L2 error {rel:g}")
        return rel

    with torch.inference_mode():
        for typ in (torch.float32, torch.float64):
            if lengths:
                for n in lengths:
                    x = torch.randn(32, n, dtype=typ, generator=generator)
                    h = torch.fft.rfft(torch.randn(n, dtype=typ, generator=generator))
                    compare(
                        "torch",
                        "rfft",
                        x,
                        lambda: torch.fft.rfft(x),
                        scope,
                        check,
                        blocks,
                    )
                    compare(
                        "torch",
                        "circular-conv",
                        x,
                        lambda: torch.fft.irfft(torch.fft.rfft(x) * h, n=n),
                        scope,
                        check,
                        blocks,
                    )
                    y = torch.randn(2, 3, 35, n, dtype=typ, generator=generator)
                    mask = torch.randn(
                        3, 35, n // 2 + 1, dtype=typ, generator=generator
                    )
                    compare(
                        "torch",
                        "spectral-filter",
                        y,
                        lambda: torch.fft.irfft2(torch.fft.rfft2(y) * mask, s=(35, n)),
                        scope,
                        check,
                        blocks,
                    )
                continue
            for n in (1024, 8192):
                x = torch.randn(64, n, dtype=typ, generator=generator)
                compare(
                    "torch", "rfft", x, lambda: torch.fft.rfft(x), scope, check, blocks
                )
            c = torch.randn(
                2**20,
                generator=generator,
                dtype=(torch.complex64 if typ == torch.float32 else torch.complex128),
            )
            compare("torch", "fft", c, lambda: torch.fft.fft(c), scope, check, blocks)
            x = torch.randn(8, 65536, dtype=typ, generator=generator)
            h = torch.fft.rfft(torch.randn(65536, dtype=typ, generator=generator))
            compare(
                "torch",
                "circular-conv",
                x,
                lambda: torch.fft.irfft(torch.fft.rfft(x) * h),
                scope,
                check,
                blocks,
            )
            x = torch.randn(8, 4, 128, 128, dtype=typ, generator=generator)
            mask = torch.randn(4, 128, 65, dtype=typ, generator=generator)
            compare(
                "torch",
                "spectral-filter",
                x,
                lambda: torch.fft.irfft2(torch.fft.rfft2(x) * mask),
                scope,
                check,
                blocks,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", choices=["scipy", "torch", "both"], default="both")
    p.add_argument("--blocks", type=int, default=20)
    p.add_argument(
        "--holdout", type=Path, help="validate lengths below 1024 in a holdout.csv file"
    )
    args = p.parse_args()
    lengths = []
    if args.holdout:
        with args.holdout.open() as manifest:
            lengths = [
                int(r["n"]) for r in csv.DictReader(manifest) if int(r["n"]) < 1024
            ]
        if not lengths:
            p.error("empty validation set")
    if args.blocks < 2 or args.blocks % 2:
        p.error("use an even number of blocks >= 2")
    print(f"# Python {platform.python_version()}, NumPy {np.__version__}")
    print_row(
        [
            "host",
            "task",
            "shape",
            "dtype",
            "blocks",
            "reps",
            "stock_ms",
            "wtfft_ms",
            "paired_ratio",
            "relative_l2",
        ]
    )
    if args.host != "torch":
        scipy_cases(args.blocks, lengths)
    if args.host != "scipy":
        torch_cases(args.blocks, lengths)
