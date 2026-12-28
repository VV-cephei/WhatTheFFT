"""Cross-check the shared C library, including padded in-place batches."""

import argparse
import ctypes as ct
from itertools import product

import numpy as np


def library(path):
    lib = ct.CDLL(str(path))
    ptr = ct.c_void_p
    lib.wtfft_create_nd.argtypes = [
        ct.c_int,
        ct.POINTER(ct.c_int),
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_double,
    ]
    lib.wtfft_create_nd.restype = ptr
    lib.wtfft_many.argtypes = [ptr, ptr, ptr, ct.c_size_t]
    lib.wtfft_many.restype = ct.c_int
    lib.wtfft_destroy.argtypes = [ptr]
    lib.wtfft_destroy.restype = None
    for f in (lib.wtfft_input_bytes, lib.wtfft_output_bytes, lib.wtfft_batch_width):
        f.argtypes = [ptr]
        f.restype = ct.c_size_t
    return lib


def check(lib, shape, dtype, kind, sign, rng, batch=2, unscaled=False):
    # NumPy 1.x caps rank at 32 including the batch axis. A leading
    # singleton has no effect on a DFT. Keep the full rank for the C plan.
    reference_shape = shape[1:] if len(shape) == 32 and shape[0] == 1 else shape
    full = (batch,) + reference_shape
    axes = tuple(range(1, len(full)))
    compact = full[:-1] + (full[-1] // 2 + 1,)
    complex_dtype = np.complex64 if dtype == np.float32 else np.complex128
    scale = 1.0 if unscaled else (0.25 if sign < 0 else 1 / np.prod(shape))
    src = rng.standard_normal(compact if kind in (2, 3) else full)
    if kind not in (1, 4):
        src = (src + 1j * rng.standard_normal(src.shape)).astype(complex_dtype)
    else:
        src = src.astype(dtype)
    original = src.copy()
    if kind == 1:
        ref = np.fft.rfftn(src, axes=axes) * scale
    elif kind == 2:
        ref = np.fft.irfftn(src, s=reference_shape, axes=axes)
    elif kind == 3:
        ref = (
            np.fft.irfftn(src.conj(), s=reference_shape, axes=axes, norm="forward")
            * scale
        )
    elif kind == 4:
        ref = np.fft.rfftn(src, axes=axes).conj() * scale
    elif sign < 0:
        ref = np.fft.fftn(src, axes=axes) * scale
    else:
        ref = np.fft.ifftn(src, axes=axes, norm="forward" if unscaled else "backward")
    out_type = dtype if kind in (2, 3) else complex_dtype
    dest = np.empty(ref.shape, dtype=out_type)
    dims = (ct.c_int * len(shape))(*shape)
    plan = lib.wtfft_create_nd(
        len(shape), dims, kind, np.dtype(dtype).itemsize, sign, scale
    )
    assert plan, (shape, dtype, kind, sign)
    try:
        width = lib.wtfft_batch_width(plan)
        assert width >= 1
        if any(n != 1 for n in shape[:-1]):
            assert width == 1
        assert batch * lib.wtfft_input_bytes(plan) == src.nbytes
        assert batch * lib.wtfft_output_bytes(plan) == dest.nbytes
        assert lib.wtfft_many(plan, src.ctypes.data, dest.ctypes.data, batch) == 0
        assert np.array_equal(original, src)
        eps = np.finfo(dtype).eps * 45
        magnitude = np.sqrt(np.mean(abs(ref) ** 2))
        np.testing.assert_allclose(dest, ref, rtol=eps, atol=eps * magnitude)
        # Misalign the buffer by one scalar relative to SIMD boundaries.
        raw = np.zeros(
            max(src.nbytes, dest.nbytes) // np.dtype(dtype).itemsize + 2, dtype
        )
        buf = raw[1:-1].reshape(full[:-1] + (-1,))
        buf[..., : src.view(dtype).shape[-1]] = src.view(dtype)
        assert lib.wtfft_many(plan, buf.ctypes.data, buf.ctypes.data, batch) == 0
        result = buf[..., : dest.view(dtype).shape[-1]].view(out_type)
        np.testing.assert_allclose(result, ref, rtol=eps, atol=eps * magnitude)
        assert raw[0] == raw[-1] == 0
    finally:
        lib.wtfft_destroy(plan)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library")
    p.add_argument("--max-power", type=int, default=16)
    p.add_argument(
        "--full",
        action="store_true",
        help="check every length 1..2048 plus larger composite, prime and multidimensional cases",
    )
    args = p.parse_args()
    if not 4 <= args.max_power <= 24:
        p.error("--max-power must be in [4, 24]")
    lib = library(args.library)
    rng = np.random.default_rng(2026)
    lengths = set(range(1, 130)) | {1 << m for m in range(4, args.max_power + 1)}
    lengths.update(
        [
            192,
            210,
            243,
            257,
            315,
            480,
            625,
            1000,
            1023,
            1500,
            2400,
            4093,
            11025,
            22050,
            44100,
            48000,
            96000,
        ]
    )
    if args.full:
        lengths.update(range(1, 2049))
        lengths.update((2197, 3024))
        # Prime pairs, square and cube residues, and direct/Rader boundaries.
        lengths.update(
            (
                47 * 47,
                17 * 193,
                61 * 101,
                67 * 109,
                113 * 193,
                17**3,
                9 * 17 * 23,
                32 * 107,
            )
        )
        lengths.update((2053, 4095, 4097, 8191, 8193, 10007, 65521, 65537, 131071))
        # Multiple stages per supported factor, neighboring lengths, and
        # products with large factors requiring the convolution path.
        for r in (2, 3, 5, 7, 11, 13, 17, 19, 31):
            for s in (2, 3, 5, 7, 11, 13, 17):
                for base in (16, 27, 70, 125, 243):
                    lengths.add(base * r * s)
        # Exercise large mixed-radix matrix plans with different packet
        # boundaries. Keep the command-line cap on these memory-heavy cases.
        lengths.update(
            n
            for n in (393216, 786432, 1000000, 1536000, 2048000)
            if n <= (1 << args.max_power)
        )
        for m in range(11, min(17, args.max_power) + 1):
            lengths.update(((1 << m) - 1, (1 << m) + 1))
    shapes = [(n,) for n in sorted(lengths)] + [
        (2, 3),
        (3, 4),
        (4, 1),
        (9, 9),
        (11, 17),
        (32, 64),
        (48, 25),
        (63, 33),
        (256, 257),
        (512, 256),
        (3, 65, 66),
        (1024, 35),
        (2048, 17),
        (4, 7, 13),
        (2, 1, 16),
        (3, 5, 6, 7),
        (1, 3, 4, 12),
        (8, 17, 32),
    ]
    if args.full:
        for h in (1, 2, 5, 8, 17, 33, 65, 127):
            for w in (1, 2, 3, 9, 17, 29, 32, 45, 77, 143):
                shapes.append((h, w))
        shapes.extend(
            (
                (11, 13, 17),
                (3, 7, 37),
                (3, 25, 2, 45),
                (4, 1, 7, 1, 13),
                (1,) * 31 + (7,),
                (12, 15, 70),
                (480, 640),
                (511, 512),
                (512, 513),
            )
        )
    count = 0
    for case in product(
        shapes,
        (np.float32, np.float64),
        ((0, -1), (0, 1), (1, -1), (2, 1), (3, -1), (4, 1)),
    ):
        shape, dtype, op = case
        try:
            check(lib, shape, dtype, *op, rng)
            # Short unscaled complex transforms use different schedules.
            if args.full and len(shape) == 1 and shape[0] <= 512 and op[0] == 0:
                check(lib, shape, dtype, *op, rng, batch=1, unscaled=True)
                count += 1
            if (
                args.full
                and len(shape) == 1
                and shape[0]
                in (
                    1,
                    2,
                    3,
                    5,
                    11,
                    16,
                    24,
                    32,
                    45,
                    48,
                    70,
                    77,
                    90,
                    96,
                    136,
                    143,
                    169,
                    240,
                    251,
                    256,
                    273,
                    315,
                    324,
                    420,
                    480,
                    489,
                    584,
                    675,
                    720,
                    782,
                    815,
                    1978,
                    978,
                    1000,
                    1024,
                    1141,
                    1620,
                    2197,
                    3024,
                    4093,
                    5005,
                    11025,
                    44100,
                )
            ):
                for batch in (1, 3, 4, 7, 8, 9, 17):
                    check(lib, shape, dtype, *op, rng, batch=batch)
                    count += 1
        except Exception:
            print("Failed", case)
            raise
        count += 1
    print(f"Verified {count} transform cases, each out of place and in place.")


if __name__ == "__main__":
    main()
