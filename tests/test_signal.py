"""Strict dispatch and reference checks for common signal-processing calls."""

import numpy as np
import pytest
from scipy import fft, signal

from whatthefft import _core, scipy_backend


def compare(monkeypatch, fn, expected_calls=1):
    reference = fn()
    execute = _core.execute
    calls = []

    def count(plan, x, y):
        calls.append((x.shape, y.shape))
        return execute(plan, x, y)

    with monkeypatch.context() as patch:
        patch.setattr(_core, "execute", count)
        with fft.set_backend(scipy_backend, only=True):
            result = fn()

    assert len(calls) >= expected_calls
    if not isinstance(reference, tuple):
        result, reference = (result,), (reference,)
    assert len(result) == len(reference)
    for got, want in zip(result, reference):
        assert got.shape == want.shape and got.dtype == want.dtype
        tol = 160 * np.finfo(got.dtype).eps
        np.testing.assert_allclose(
            got, want, rtol=tol, atol=tol * max(1, np.max(abs(want)))
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("nfft", [127, 128, 175, 192, 257])
def test_analysis_and_synthesis(monkeypatch, dtype, nfft):
    rng = np.random.default_rng(812)
    x = rng.normal(size=(2, 1579)).astype(dtype)
    real = not np.iscomplexobj(x)
    if not real:
        x.imag = rng.normal(size=x.shape)
    original = x.copy()
    frame = dict(nperseg=127, noverlap=73, nfft=nfft)
    analysis = dict(**frame, return_onesided=real)
    compare(monkeypatch, lambda: signal.welch(x, **analysis))
    compare(monkeypatch, lambda: signal.csd(x[0], x[1], **analysis))
    compare(monkeypatch, lambda: signal.spectrogram(x, **analysis))
    compare(monkeypatch, lambda: signal.stft(x, **analysis))
    z = signal.stft(x, **analysis)[2]
    compare(monkeypatch, lambda: signal.istft(z, input_onesided=real, **frame))
    np.testing.assert_array_equal(x, original)


@pytest.mark.parametrize("nfft", [97, 256, 341, 512])
def test_periodogram_nfft(monkeypatch, nfft):
    x = np.random.default_rng(13).normal(size=(256, 3))
    compare(monkeypatch, lambda: signal.periodogram(x, nfft=nfft, axis=0))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_filters_and_resampling(monkeypatch, dtype):
    x = np.random.default_rng(76).normal(size=5005).astype(dtype)
    k = x[:75].copy()
    compare(monkeypatch, lambda: signal.fftconvolve(x, k, mode="same"), 3)
    compare(monkeypatch, lambda: signal.oaconvolve(x, k), 3)
    compare(monkeypatch, lambda: signal.correlate(x, k, method="fft"), 3)
    compare(monkeypatch, lambda: signal.resample(x, 3047), 2)
    compare(monkeypatch, lambda: signal.hilbert(x, N=4999), 2)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_window_views(monkeypatch, dtype):
    rng = np.random.default_rng(361)
    data = rng.standard_normal((3, 17, 945, 2)).astype(dtype)
    x = data[..., 0]
    original = data.copy()
    cases = (x, x[0, ::-1], x[:, ::2], x[:, :, :901], x[0, :, ::-1])
    references = [fft.rfft(a, norm="ortho") for a in cases]
    seen = []
    execute = _core.execute

    def observe(plan, src, dst):
        seen.append(np.shares_memory(src, data))
        return execute(plan, src, dst)

    monkeypatch.setattr(_core, "execute", observe)
    with fft.set_backend(scipy_backend, only=True):
        for a, ref in zip(cases, references):
            out = fft.rfft(a, norm="ortho")
            tol = 100 * np.finfo(dtype).eps
            np.testing.assert_allclose(out, ref, rtol=tol, atol=tol)
    assert seen[0]
    np.testing.assert_array_equal(data, original)
