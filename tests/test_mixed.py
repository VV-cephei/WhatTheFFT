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
    "n",
    [
        9,
        18,
        24,
        45,
        48,
        70,
        77,
        90,
        143,
        144,
        169,
        240,
        315,
        324,
        420,
        480,
        675,
        720,
        1331,
        1620,
        2197,
        3024,
        5005,
        11025,
    ],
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
    "n",
    [
        17,
        31,
        97,
        257,
        323,
        424,
        489,
        815,
        823,
        856,
        929,
        978,
        1141,
        1271,
        2197,
        3937,
        4093,
    ],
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


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [45, 273, 324, 675, 735])
def test_singleton_dimensions_preserve_batching(n, dtype):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(17, n)).astype(dtype)
    for inverse in (True, False):
        flat = wt.Plan(n, inverse=inverse, real=True, dtype=dtype)
        src = sp.rfft(x) if inverse else x
        expected = x if inverse else sp.rfft(x)
        for shape in ((1, n), (1, 1, n)):
            plan = wt.Plan(shape, inverse=inverse, real=True, dtype=dtype)
            assert plan.batch_width == flat.batch_width
            y = plan(src.reshape((17,) + plan.input_shape))
            check_rows(y.reshape(expected.shape), expected)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize(
    "n", [16, 45, 63, 75, 104, 136, 273, 315, 324, 489, 584, 675, 815, 978, 1141, 9125]
)
def test_complex_batch_isolation(n, dtype):
    rng = np.random.default_rng(n)
    raw = rng.normal(size=(17, n + 3, 2)).astype(np.empty((), dtype).real.dtype)
    x = raw.view(dtype).reshape(17, -1)[:, :n]
    x *= np.resize(np.array([2**30, 2.0**-30, 0, 1], dtype=dtype), len(x))[:, None]
    f = wt.Plan(n, dtype=dtype, norm="ortho")
    b = wt.Plan(n, dtype=dtype, inverse=True, norm="ortho")
    assert f.batch_width == b.batch_width
    for source in (x, x[::-1], x[:, ::-1], np.broadcast_to(x[0], x.shape)):
        expected = sp.fft(source, norm="ortho")
        check_rows(f(source), expected)
        check_rows(b(expected), source)
    source = x.copy()
    source[3, 0] = np.nan
    indices = np.arange(len(source)) != 3
    y = f(source)
    check_rows(y[indices], sp.fft(source[indices], norm="ortho"))
    check_rows(b(y)[indices], source[indices])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [16, 24, 45, 96, 210, 315, 324, 675, 1536])
def test_overlapping_frames_and_padding(n, dtype):
    rng = np.random.default_rng(n)
    signal = rng.normal(size=10 * n).astype(dtype)
    original = signal.copy()
    frames = np.lib.stride_tricks.sliding_window_view(signal, n)[:: n // 2]
    forward = wt.Plan(n, real=True, dtype=dtype)
    inverse = wt.Plan(n, real=True, inverse=True, dtype=dtype)
    z = forward(frames)
    check_rows(z, sp.rfft(frames))
    padded = np.pad(z, ((0, 0), (0, 5)))[:, :-5]
    check_rows(inverse(padded), frames)
    np.testing.assert_array_equal(original, signal)


@pytest.mark.parametrize(
    ("dtype", "n"),
    [
        (np.complex128, n)
        for n in (24, 40, 48, 72, 80, 96, 120, 144, 160, 192, 200, 216, 240)
    ]
    + [
        (np.complex64, n) for n in (48, 96, 144, 192, 240, 288, 320, 384, 400, 432, 480)
    ],
)
def test_unscaled_short_mixed(n, dtype):
    # Both directions use the compact schedule only when scale is one.
    # A one-row plan cannot delegate to a grouped transform.
    rng = np.random.default_rng(n)
    x = (rng.normal(size=n) + 1j * rng.normal(size=n)).astype(dtype)
    original = x.copy()
    check_rows(wt.fft(x, norm="none"), sp.fft(x))
    check_rows(wt.ifft(x, norm="none"), sp.ifft(x, norm="forward"))
    np.testing.assert_array_equal(original, x)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "n",
    [
        17 * 17,
        17 * 23,
        2 * 17 * 23,
        2 * 23 * 43,
        19 * 47,
        47 * 47,
        17 * 97,
        61 * 101,
        67 * 109,
        113 * 193,
        4 * 19,
        7 * 31,
        8 * 47,
        9 * 53,
        25 * 79,
        64 * 107,
        16 * 127,
        9 * 17 * 23,
        3 * 17**3,
    ],
)
def test_large_prime_factors(dtype, n):
    """Exercise direct, Rader and mixed pairs, including the Bluestein boundary."""
    rng = np.random.default_rng(n + 7)
    x = rng.standard_normal((3, n)).astype(dtype)
    z = x + 1j * rng.standard_normal(x.shape).astype(dtype)
    for norm in ("backward", "ortho"):
        check_rows(wt.fft(z, norm=norm), sp.fft(z, norm=norm))
        check_rows(wt.ifft(z, norm=norm), sp.ifft(z, norm=norm))
        check_rows(wt.rfft(x, norm=norm), sp.rfft(x, norm=norm))
        h = z[:, : n // 2 + 1].copy()
        check_rows(wt.irfft(h, n=n, norm=norm), sp.irfft(h, n=n, norm=norm))
        check_rows(wt.hfft(h, n=n, norm=norm), sp.hfft(h, n=n, norm=norm))
        check_rows(wt.ihfft(x, norm=norm), sp.ihfft(x, norm=norm))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [17, 29, 61, 97, 109, 261, 323, 653, 1009, 17 * 109])
def test_prime_groups_and_tail(dtype, n):
    """Check full groups plus one remainder in every independent direction."""
    rng = np.random.default_rng(24 * n)
    a = rng.normal(size=(17, n)).astype(dtype)
    z = a + 1j * rng.normal(size=a.shape).astype(dtype)
    h = z[:, : n // 2 + 1].copy()
    for name, src in [
        ("fft", z),
        ("ifft", z),
        ("rfft", a),
        ("irfft", h),
        ("hfft", h),
        ("ihfft", a),
    ]:
        original = src.copy()
        got = getattr(wt, name)(src, n=n, norm="ortho")
        check_rows(got, getattr(sp, name)(src, n=n, norm="ortho"))
        np.testing.assert_array_equal(src, original)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(29, 13), (97, 26), (323, 9), (257, 11)])
def test_prime_column_tails(dtype, shape):
    rng = np.random.default_rng(sum(shape))
    a = rng.standard_normal(shape).astype(dtype)
    z = a + 1j * rng.normal(size=shape).astype(dtype)
    for name, src in [("fft2", z), ("ifft2", z), ("rfft2", a)]:
        check_rows(getattr(wt, name)(src), getattr(sp, name)(src))
    compact = sp.rfft2(a)
    check_rows(wt.irfft2(compact, s=shape), a)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [65539, 93979, 188767])
def test_two_sided_chirp_boundaries(dtype, n):
    # Odd lengths straddle the cache threshold for the full and compact
    # products. Inverse data include an imaginary DC value to be ignored.
    rng = np.random.default_rng(3 * n)
    z = rng.normal(size=(1, n)).astype(dtype)
    c = z + 1j * rng.normal(size=z.shape).astype(dtype)
    h = c[..., : n // 2 + 1].copy()
    for name, src in [("rfft", z), ("irfft", h), ("fft", c), ("ifft", c)]:
        original = src.copy()
        check_rows(
            getattr(wt, name)(src, n=n, norm="ortho"),
            getattr(sp, name)(src, n=n, norm="ortho"),
        )
        np.testing.assert_array_equal(src, original)
