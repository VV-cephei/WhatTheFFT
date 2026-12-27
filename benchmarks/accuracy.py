"""Check NumPy-facing FFTs against direct high-precision DFTs and extended precision."""

import argparse
import csv
import math
import sys

import mpmath as mp
import numpy as np
import scipy.fft

import whatthefft as wt


def direct(x, n, inverse, real):
    """Quadratic reference with exact conversion of the input binary floats."""
    with mp.workdps(80):
        sign = 1 if inverse else -1
        roots = [mp.exp(2j * sign * mp.pi * k / n) for k in range(n)]
        src = [mp.mpc(float(z.real), float(z.imag)) for z in x]
        if real and inverse:
            # Restore only the conjugate partners of the interior bins.
            # Imaginary endpoint components do not enter a real inverse.
            src[0] = src[0].real
            if not n % 2:
                src[-1] = src[-1].real
            src.extend(mp.conj(src[k]) for k in range((n - 1) // 2, 0, -1))
        result = [
            mp.fsum(v * roots[j * k % n] for j, v in enumerate(src)) for k in range(n)
        ]
        if inverse:
            return [(v.real if real else v) / n for v in result]
        return result[: n // 2 + 1] if real else result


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
    inverse = kind.startswith("i")
    tag = kind.removeprefix("i")
    real = tag.startswith("r")
    dtype = {
        "c64": np.complex64,
        "c128": np.complex128,
        "r32": np.float32,
        "r64": np.float64,
    }[tag]
    if real and inverse:
        dtype = np.complex64 if tag == "r32" else np.complex128
    x = rng.standard_normal(n // 2 + 1 if real and inverse else n)
    if inverse or not real:
        x = x + 1j * rng.standard_normal(x.size)
    x = x.astype(dtype)
    if pattern == "cancellation":
        # Many large, nearly cancelling contributions to the DC bin.
        x[::2] += 32
        x[1::2] -= 32
        x[-1] -= x.sum(dtype=np.clongdouble if np.iscomplexobj(x) else np.longdouble)
    operation = ("i" if inverse else "") + ("rfft" if real else "fft")
    y = getattr(wt, operation)(x, n=n)
    if direct_dft:
        rel, rms = small_error(y, direct(x, n, inverse, real))
    else:
        high = np.clongdouble if np.iscomplexobj(x) else np.longdouble
        ref = getattr(scipy.fft, operation)(x.astype(high), n=n)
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
    p.add_argument(
        "--inverse",
        action="store_true",
        help="Check normalized inverse transforms with independent complex input",
    )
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
        if args.inverse:
            kind = "i" + kind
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
