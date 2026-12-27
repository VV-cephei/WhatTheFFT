"""Check NumPy-facing FFTs against direct high-precision DFTs and extended precision."""

import argparse
import csv
import math
import sys

import mpmath as mp
import numpy as np
import scipy.fft

import whatthefft as wt


def direct(x):
    """Quadratic reference with exact conversion of the input binary floats."""
    n = len(x)
    with mp.workdps(80):
        roots = [mp.exp(-2j * mp.pi * k / n) for k in range(n)]
        src = [mp.mpc(float(z.real), float(z.imag)) for z in x]
        result = [
            mp.fsum(v * roots[j * k % n] for j, v in enumerate(src)) for k in range(n)
        ]
        return result if np.iscomplexobj(x) else result[: n // 2 + 1]


def small_error(values, reference):
    with mp.workdps(80):
        diff = [
            abs(mp.mpc(float(y.real), float(y.imag)) - r) ** 2
            for y, r in zip(values, reference, strict=True)
        ]
        energy = mp.fsum(abs(z) ** 2 for z in reference)
        err = mp.fsum(diff)
        return float(mp.sqrt(err / energy)), float(mp.sqrt(err / len(diff)))


def measure(n, kind, direct_dft, pattern, rng):
    dtype = {
        "c64": np.complex64,
        "c128": np.complex128,
        "r32": np.float32,
        "r64": np.float64,
    }[kind]
    x = rng.standard_normal(n)
    if kind.startswith("c"):
        x = x + 1j * rng.standard_normal(n)
    x = x.astype(dtype)
    if pattern == "cancellation":
        # Many large, nearly cancelling contributions to the DC bin.
        x[::2] += 32
        x[1::2] -= 32
        x[-1] -= x.sum(dtype=np.clongdouble if kind.startswith("c") else np.longdouble)
    if kind.startswith("c"):
        y = wt.fft(x)
    else:
        y = wt.rfft(x)
    if direct_dft:
        rel, rms = small_error(y, direct(x))
    else:
        if kind.startswith("c"):
            ref = scipy.fft.fft(x.astype(np.clongdouble))
        else:
            ref = scipy.fft.rfft(x.astype(np.longdouble))
        if ref.real.dtype != np.dtype(np.longdouble):
            raise RuntimeError("SciPy did not preserve extended precision")
        diff = abs(y - ref) ** 2
        rel = float(np.sqrt(diff.sum() / np.sum(abs(ref) ** 2)))
        rms = float(np.sqrt(diff.mean()))
    tol = 2e-5 if dtype in (np.complex64, np.float32) else 2e-11
    if not math.isfinite(rms) or not rel < tol:
        raise ArithmeticError(f"accuracy failure {kind=} {n=} {rel=}")
    return [
        kind,
        n,
        pattern,
        "mpmath-80dps" if direct_dft else "scipy-longdouble",
        f"{rel:.7g}",
        f"{rms:.7g}",
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-power", type=int, default=22, choices=range(10, 25))
    p.add_argument("--lengths", nargs="*", type=int, default=[])
    args = p.parse_args()
    precision = np.finfo(np.longdouble).nmant + 1
    if precision <= 53:
        p.error(
            "Extended-precision sweeps require long double with more than 53 significand bits"
        )
    sizes = {1 << m for m in range(4, args.max_power + 1)}
    sizes.update(
        [
            97,
            143,
            243,
            315,
            480,
            625,
            960,
            1000,
            1200,
            1536,
            2048,
            3003,
            3072,
            4093,
            4800,
            11025,
            44100,
            48000,
            96000,
            1000000,
        ]
    )
    sizes.update(args.lengths)
    rng = np.random.default_rng(98217)
    print(f"# long double significand {precision} bits, seed 98217")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["kind", "n", "pattern", "reference", "relative_l2", "absolute_rms"]
    )
    for kind in ["r32", "r64", "c64", "c128"]:
        for n in [5, 11, 16, 29, 32, 45, 64, 77, 97, 143]:
            for pattern in ("random", "cancellation"):
                writer.writerow(measure(n, kind, True, pattern, rng))
        for n in sorted(sizes):
            writer.writerow(measure(n, kind, False, "random", rng))
            if n <= 65536:
                writer.writerow(measure(n, kind, False, "cancellation", rng))
            if n >= (1 << 17):
                wt.clear_cache()
        sys.stdout.flush()


if __name__ == "__main__":
    main()
