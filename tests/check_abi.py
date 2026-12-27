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
    for f in (lib.wtfft_input_bytes, lib.wtfft_output_bytes):
        f.argtypes = [ptr]
        f.restype = ct.c_size_t
    return lib


def check(lib, shape, dtype, kind, sign, rng):
    batch = 2
    full = (batch,) + shape
    axes = tuple(range(1, len(full)))
    compact = full[:-1] + (full[-1] // 2 + 1,)
    complex_dtype = np.complex64 if dtype == np.float32 else np.complex128
    scale = 0.25 if sign < 0 else 1 / np.prod(shape)
    src = rng.standard_normal(compact if kind == 2 else full)
    if kind != 1:
        src = (src + 1j * rng.standard_normal(src.shape)).astype(complex_dtype)
    else:
        src = src.astype(dtype)
    original = src.copy()
    if kind == 1:
        ref = np.fft.rfftn(src, axes=axes) * scale
    elif kind == 2:
        ref = np.fft.irfftn(src, s=shape, axes=axes)
    elif sign < 0:
        ref = np.fft.fftn(src, axes=axes) * scale
    else:
        ref = np.fft.ifftn(src, axes=axes)
    out_type = dtype if kind == 2 else complex_dtype
    dest = np.empty(ref.shape, dtype=out_type)
    dims = (ct.c_int * len(shape))(*shape)
    plan = lib.wtfft_create_nd(
        len(shape), dims, kind, np.dtype(dtype).itemsize, sign, scale
    )
    assert plan, (shape, dtype, kind, sign)
    try:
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
    args = p.parse_args()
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
    count = 0
    for case in product(
        shapes, (np.float32, np.float64), ((0, -1), (0, 1), (1, -1), (2, 1))
    ):
        shape, dtype, op = case
        try:
            check(lib, shape, dtype, *op, rng)
        except Exception:
            print("Failed", case)
            raise
        count += 1
    print(f"Verified {count} transform cases, each out of place and in place.")


if __name__ == "__main__":
    main()
