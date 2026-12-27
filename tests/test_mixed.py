"""Regression tests for mixed lengths, compact real spectra and batched tails."""

import numpy as np
import pytest
from scipy import fft as sp

import whatthefft as wt


def check_rows(got, expected):
    # A single norm over the batch could hide contamination of a small row
    # by a much larger neighbor. Do the comparison in double per row.
    assert got.shape == expected.shape
    assert got.dtype == expected.dtype
    error = np.linalg.norm((got - expected).astype(np.complex128), axis=-1)
    scale = np.linalg.norm(expected.astype(np.complex128), axis=-1)
    assert np.all(error <= 64 * np.finfo(expected.dtype).eps * scale)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "n", [9, 18, 45, 70, 77, 90, 143, 315, 324, 420, 1331, 5005, 11025]
)
def test_independent_rows_and_remainders(n, dtype):
    rng = np.random.default_rng(n)
    forward = wt.Plan(n, real=True, dtype=dtype, norm="ortho")
    inverse = wt.Plan(n, real=True, inverse=True, dtype=dtype, norm="ortho")
    width = forward.batch_width
    assert width >= 1 and width == inverse.batch_width
    # Include only a partial group, exact groups and a final scalar tail.
    for count in sorted({max(1, width - 1), width, width + 1, 2 * width + 1}):
        # The large range here is deliberate. Pairing different rows as
        # real/imag components can lose essentially all of a quiet row.
        x = rng.standard_normal((count, n)).astype(dtype)
        x *= np.resize(np.array([2.0**30, 2.0**-30, 0, 1], dtype=dtype), count)[:, None]
        expected = sp.rfft(x, norm="ortho")
        y = forward(x)
        check_rows(y, expected)
        check_rows(inverse(y), x)
        # Neither DC nor an even Nyquist bin depends on its imaginary input.
        expected[:, 0].imag = 17
        if n % 2 == 0:
            expected[:, -1].imag = -3
        check_rows(inverse(expected), sp.irfft(expected, n=n, norm="ortho"))
    forward.close()
    with pytest.raises(RuntimeError):
        _ = forward.batch_width


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [63, 154, 243, 432, 735])
def test_strided_groups_and_nonfinite_isolation(n, dtype):
    rng = np.random.default_rng(n + 1)
    x = rng.normal(size=(17, 2 * n)).astype(dtype)
    for z in (
        x[:, ::2],
        x[::-1, ::-2],
        x[::-1, :n],
        np.broadcast_to(x[0, :n], (17, n)),
    ):
        ref = sp.rfft(z)
        check_rows(wt.rfft(z), ref)
        check_rows(wt.irfft(ref[::-1, ::-1], n=n), sp.irfft(ref[::-1, ::-1], n=n))
    z = x[:, ::2].copy()
    z[3, 0] = np.nan
    indices = np.arange(len(z)) != 3
    y = wt.rfft(z)
    check_rows(y[indices], sp.rfft(z[indices]))
    check_rows(wt.irfft(y, n=n)[indices], z[indices])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "n", [17, 31, 97, 257, 323, 424, 823, 856, 929, 978, 1271, 2197, 3937, 4093]
)
def test_prime_and_composite_fallbacks(n, dtype):
    rng = np.random.default_rng(n + 2)
    x = rng.normal(size=(3, n)).astype(dtype)
    z = x + 1j * rng.normal(size=x.shape).astype(dtype)
    for norm in ("forward", "backward"):
        check_rows(wt.fft(z, norm=norm), sp.fft(z, norm=norm))
        check_rows(wt.ifft(z, norm=norm), sp.ifft(z, norm=norm))
        check_rows(wt.rfft(x, norm=norm), sp.rfft(x, norm=norm))
        half = z[:, : n // 2 + 1]
        check_rows(wt.irfft(half, n=n, norm=norm), sp.irfft(half, n=n, norm=norm))
