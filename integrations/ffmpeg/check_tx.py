"""Compare AVTXContext dispatch with independent NumPy transforms."""

import argparse
import ctypes as ct
import csv
import errno
from pathlib import Path

import numpy as np

INPLACE, UNALIGNED = 1, 2
FUNCTION = ct.CFUNCTYPE(None, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_ssize_t)


def aligned(count, dtype, offset=0):
    # Leave a guard area on both sides and optionally break SIMD alignment.
    buf = np.full(count + 128, -83, dtype=dtype)
    start = 64 + ((-buf.ctypes.data) % 64) // buf.itemsize + offset
    return buf[start : start + count]


def check(lib, n, precision, real, inverse, flags, rng):
    single = precision == 4
    scalar = np.float32 if single else np.float64
    complex_ = np.complex64 if single else np.complex128
    kind = (6 if single else 7) if real else (0 if single else 2)
    scale = (ct.c_float if single else ct.c_double)(1 / n if inverse else 0.75)
    ctx, execute = ct.c_void_p(), FUNCTION()
    result = lib.av_tx_init(
        ct.byref(ctx), ct.byref(execute), kind, int(inverse), n, ct.byref(scale), flags
    )
    if result == -errno.ENOSYS:
        raise NotImplementedError(
            f"av_tx_init ENOSYS at {n=} {kind=} {flags=} {inverse=}"
        )
    if result:
        raise RuntimeError(f"av_tx_init {result} at {n=} {kind=} {flags=} {inverse=}")
    try:
        incoming = aligned(2 * n + 2, scalar, int(bool(flags & UNALIGNED)))
        outgoing = (
            incoming
            if flags & INPLACE
            else aligned(2 * n + 2, scalar, int(bool(flags & UNALIGNED)))
        )
        if real and inverse:
            src = incoming[: n + 2].view(complex_)
            src[:] = np.fft.rfft(rng.normal(size=n))
            ref = np.fft.irfft(src, n=n) * (scale.value * n)
            dst = outgoing[:n]
        elif real:
            src = incoming[:n]
            src[:] = rng.normal(size=n)
            ref = np.fft.rfft(src) * scale.value
            dst = outgoing[: n + 2].view(complex_)
        else:
            src = incoming[: 2 * n].view(complex_)
            src[:] = rng.normal(size=n) + 1j * rng.normal(size=n)
            ref = np.fft.ifft(src) * n if inverse else np.fft.fft(src)
            dst = outgoing[: 2 * n].view(complex_)
        execute(ctx, dst.ctypes.data, src.ctypes.data, src.itemsize)
        for a in [incoming, outgoing]:
            offset = (a.ctypes.data - a.base.ctypes.data) // a.itemsize
            if (a.base[:offset] != -83).any() or (
                a.base[offset + a.size :] != -83
            ).any():
                raise RuntimeError("AVTX wrote outside its buffer")
        err = np.linalg.norm(dst - ref) / np.linalg.norm(ref)
        if not err < (3e-5 if single else 3e-11):
            raise ArithmeticError(f"{n=} {kind=} {flags=} {inverse=} {err=}")
        return float(err)
    finally:
        lib.av_tx_uninit(ct.byref(ctx))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument("--holdout", type=Path)
    p.add_argument(
        "--report-unsupported",
        action="store_true",
        help="record stock AVERROR(ENOSYS) separately",
    )
    args = p.parse_args()
    lib = ct.CDLL(str(args.library.resolve()))
    lib.av_tx_init.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(FUNCTION),
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_void_p,
        ct.c_uint64,
    ]
    lib.av_tx_init.restype = ct.c_int
    lib.av_tx_uninit.argtypes = [ct.POINTER(ct.c_void_p)]
    lib.av_tx_uninit.restype = None
    lengths = [
        64,
        128,
        240,
        256,
        315,
        480,
        512,
        960,
        1000,
        1024,
        1536,
        2048,
        4096,
        8192,
        65536,
    ]
    if args.holdout:
        with args.holdout.open() as f:
            lengths += [int(r["n"]) for r in csv.DictReader(f) if int(r["n"]) < 1024]
    for width in [4, 8]:
        errors = []
        unsupported = []
        for n in lengths:
            for real in [False, True]:
                if real and n % 2:
                    continue
                for inverse in [False, True]:
                    flags = [0]
                    if n in (256, 1024):
                        flags.append(UNALIGNED)
                        if not real:
                            flags.append(INPLACE)
                    for flag in flags:
                        rng = np.random.default_rng(
                            [82, n, width, int(real), int(inverse), flag]
                        )
                        try:
                            errors.append(
                                check(lib, n, width, real, inverse, flag, rng)
                            )
                        except NotImplementedError as exc:
                            if not args.report_unsupported:
                                raise
                            unsupported.append(str(exc))
        for reason in unsupported:
            print(reason)
        print(
            f"f{8 * width} passed {len(errors)} AVTX cases, {len(unsupported)} unsupported, worst relative L2 {max(errors):.4g}"
        )


if __name__ == "__main__":
    main()
