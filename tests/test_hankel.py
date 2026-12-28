"""Check the logarithmic grid, singular coefficients and both dispatch directions."""

import numpy as np
import pytest
from scipy import fft as sp

import whatthefft as wt
from whatthefft import _core, scipy_backend


@pytest.mark.parametrize("n", [7, 8, 35, 128, 257])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "mu,bias", [(0.0, 0.0), (-1.0, 0.0), (1.5, 0.12), (-0.3, -0.17)]
)
def test_hankel(n, dtype, mu, bias, monkeypatch):
    dln = 0.07
    x = np.random.default_rng(4).normal(size=(2, 3, n)).astype(dtype)[..., ::-1]
    original = x.copy()
    offset = sp.fhtoffset(dln, mu, initial=-0.31, bias=bias)
    assert wt.fhtoffset(dln, mu, initial=-0.31, bias=bias) == pytest.approx(
        offset, abs=5e-13
    )
    options = dict(dln=dln, mu=mu, offset=offset, bias=bias)
    expected = sp.fht(x, **options)
    inverse = sp.ifht(x, **options)
    native = _core.execute
    calls = []

    def count(plan, a, b):
        calls.append((a.shape[-1], b.shape[-1]))
        return native(plan, a, b)

    monkeypatch.setattr(_core, "execute", count)
    with sp.set_backend(scipy_backend, only=True):
        forward = sp.fht(a=x, **options)
        backward = sp.ifht(A=x, **options)
    assert calls == [(n, n // 2 + 1), (n // 2 + 1, n)] * 2
    for y, ref in [(forward, expected), (backward, inverse)]:
        assert y.shape == ref.shape and y.dtype == ref.dtype
        tol = 4e-6 if ref.dtype == np.float32 else 4e-12
        np.testing.assert_allclose(
            y, ref, rtol=tol, atol=tol * max(1, np.max(abs(ref)))
        )
    np.testing.assert_array_equal(x, original)
    reconstructed = wt.ifht(wt.fht(x, **options), **options)
    tol = 7e-6 if x.dtype == np.float32 else 2e-11
    np.testing.assert_allclose(reconstructed, x, rtol=tol, atol=tol)


@pytest.mark.parametrize("op,bias", [("fht", -1.0), ("ifht", 1.0)])
def test_singular(op, bias):
    a = np.arange(18, dtype=np.float64).reshape(3, 6)
    kwargs = dict(mu=0.0, dln=0.2, bias=bias)
    with pytest.warns(UserWarning, match="singular"):
        ref = getattr(sp, op)(a, **kwargs)
    with pytest.warns(UserWarning, match="singular"):
        y = getattr(wt, op)(a, **kwargs)
    np.testing.assert_allclose(y, ref, rtol=2e-12, atol=2e-12)


def test_fft_helpers():
    x = np.arange(45).reshape(5, 9)
    for n in [1, 2, 5, 8, 15, 64, 511]:
        np.testing.assert_allclose(wt.fftfreq(n, 0.25), sp.fftfreq(n, 0.25))
        np.testing.assert_allclose(wt.rfftfreq(n, 0.25), sp.rfftfreq(n, 0.25))
    np.testing.assert_array_equal(wt.fftshift(x), sp.fftshift(x))
    np.testing.assert_array_equal(wt.ifftshift(wt.fftshift(x, axes=(1,)), axes=(1,)), x)
    sizes = [0, 1, 13, 77, 257, 782, 1001, 65537, 2**24 - 1, 2**24]
    for real in [True, False]:
        for n in sizes:
            assert wt.next_fast_len(n, real) == sp.next_fast_len(n, real)
            if hasattr(sp, "prev_fast_len"):
                assert wt.prev_fast_len(n, real) == sp.prev_fast_len(n, real)
            assert wt.prev_fast_len(n, real) <= n <= wt.next_fast_len(n, real)
    for op in [wt.next_fast_len, wt.prev_fast_len]:
        with pytest.raises(ValueError):
            op(-1)
        with pytest.raises(ValueError):
            op(2**24 + 1)
    wt.clear_cache()
