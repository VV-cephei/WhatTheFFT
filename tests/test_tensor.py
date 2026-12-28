"""Coverage for the managed CPU tensor path and overlap-add buffers."""

from concurrent.futures import ThreadPoolExecutor
import gc

import numpy as np
import pytest

import whatthefft as wt
from whatthefft import _core

torch = pytest.importorskip("torch")
from torch.utils.dlpack import from_dlpack, to_dlpack  # noqa: E402
from whatthefft.torch_backend import WhatTheFFT  # noqa: E402


@pytest.mark.parametrize("name", wt._FOURIER_NAMES)
@pytest.mark.parametrize("single", [True, False])
def test_tensor_fast_path(name, single, monkeypatch):
    real = name.startswith(("r", "ih"))
    compact = name.startswith(("ir", "h"))
    dtype = (
        (torch.float32 if single else torch.float64)
        if real
        else (torch.complex64 if single else torch.complex128)
    )
    n = 23
    x = torch.randn((2, 7, 1 + n // 2 if compact else n), dtype=dtype)
    original = x.clone()
    op = getattr(torch.fft, name)
    nd = name.endswith(("2", "n"))
    sizes = (7, n) if nd else n
    defaults = dict(s=[-1, n], dim=[1, -1]) if nd else dict(n=n, dim=2)
    expected = []
    actual = []
    used = []
    execute = _core.execute_tensor

    def track(*args):
        capsule = execute(*args)
        used.append(capsule is not NotImplemented)
        return capsule

    monkeypatch.setattr(_core, "execute_tensor", track)
    for norm in (None, "forward", "backward", "ortho", "forward", None):
        expected.extend(
            [
                op(x, sizes, norm=norm),
                op(input=x, norm=norm, **defaults),
                op(x, sizes, (-2, -1) if nd else -1, norm),
            ]
        )
        with WhatTheFFT(strict=True) as mode:
            actual.extend(
                [
                    op(x, sizes, norm=norm),
                    op(input=x, norm=norm, **defaults),
                    op(x, sizes, (-2, -1) if nd else -1, norm),
                ]
            )
            assert mode.calls == 3
    assert used == [True] * len(expected)
    assert len({v.data_ptr() for v in actual}) == len(expected)
    torch.testing.assert_close(x, original)
    wt.clear_cache()
    del mode, x
    for value, ref in zip(actual, expected):
        tol = 3e-5 if single else 1e-11
        torch.testing.assert_close(value, ref, rtol=tol, atol=tol)
        value.zero_()


def test_tensor_ownership_and_guards():
    pool = _core.tensor_pool()
    x = torch.randn((2, 7), dtype=torch.complex128)
    source = to_dlpack(x)
    expected = torch.fft.fft(x)

    def call(*args, **kw):
        return _core.execute_tensor(pool, source, "fft", (x, *args), kw)

    assert call(8) is NotImplemented
    assert call(7, 0) is NotImplemented
    assert call(7, norm="invalid") is NotImplemented
    assert call(out=x) is NotImplemented
    assert _core.execute_tensor(pool, source, "rfft", (x,), None) is NotImplemented
    assert _core.execute_tensor(pool, source, "fft3", (x,), None) is NotImplemented
    assert (
        _core.execute_tensor(pool, to_dlpack(x.T), "fft", (x.T,), None)
        is NotImplemented
    )
    with pytest.raises(OverflowError):
        call(2**100)
    for _ in range(8):
        call()  # exercise the destructor when the output is never consumed
    y = from_dlpack(call())
    with pytest.raises(RuntimeError):
        other = to_dlpack(y)
        from_dlpack(other)
        from_dlpack(other)
    torch.testing.assert_close(from_dlpack(source), x)
    assert call() is NotImplemented
    x = pool = source = None
    gc.collect()
    torch.testing.assert_close(y, expected)


def test_concurrent_modes_and_eviction():
    # Distinct modes may share a pool. Reuse only idle scratch space.
    arrays = [torch.randn(4, 64 + i * 17, dtype=torch.complex64) for i in range(16)]
    ref = [torch.fft.ifft(x, norm="ortho") for x in arrays]

    def transform(i):
        with WhatTheFFT(strict=True):
            return torch.fft.ifft(arrays[i], norm="ortho")

    with ThreadPoolExecutor(max_workers=4) as executor:
        outputs = list(executor.map(transform, list(range(len(arrays))) * 4))
    wt.clear_cache()
    for a, b in zip(outputs, ref * 4):
        torch.testing.assert_close(a, b, rtol=3e-5, atol=3e-5)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_overlap_add_bounds(dtype):
    frames = np.ones((3, 5, 11), dtype)
    window = np.linspace(0.25, 1, 11, dtype=dtype)
    out = np.empty((3, 25), dtype)
    _core.overlap(frames, window, out, 5, 6)
    signal, weights = np.zeros(31, dtype), np.zeros(31, dtype)
    for i in range(5):
        signal[5 * i : 5 * i + 11] += window
        weights[5 * i : 5 * i + 11] += window * window
    np.testing.assert_allclose(
        out, (signal / weights)[None, 6:].repeat(3, axis=0), rtol=1e-6
    )
    for args in [
        (frames, window, out, 5, 7),
        (frames, window, out, 0, 0),
        (frames, window, out, 12, 0),
        (frames, window, out, 5, -1),
        (frames, window, out[:2], 5, 6),
        (frames, window[:10], out, 5, 6),
        (frames, window, out.view(np.int32), 5, 6),
        (frames[0], window, window, 5, 0),
        (frames[0], window, frames[0, 0], 5, 0),
        (frames[..., ::-1], window, out, 5, 0),
    ]:
        with pytest.raises((ValueError, BufferError)):
            _core.overlap(*args)
    with pytest.raises(RuntimeError, match="window overlap"):
        _core.overlap(frames, np.zeros_like(window), out, 5, 6)
