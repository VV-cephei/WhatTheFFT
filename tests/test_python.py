from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from scipy import fft as sp
from scipy import signal

import whatthefft as wt
from whatthefft import _core, scipy_backend


def check(y, reference):
    assert y.dtype == reference.dtype
    tol = 80 * np.finfo(y.dtype).eps
    scale = max(np.linalg.norm(reference.ravel()) / np.sqrt(reference.size), 1)
    np.testing.assert_allclose(y, reference, rtol=tol, atol=tol * scale)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.float16])
@pytest.mark.parametrize("norm", [None, "backward", "forward", "ortho"])
@pytest.mark.parametrize("name", wt._FOURIER_NAMES)
def test_scipy_strict(name, norm, dtype):
    rng = np.random.default_rng(13)
    x = (8 * rng.normal(size=(7, 9, 32))).astype(dtype)[:, ::-1]
    if not name.startswith(("r", "ih")) and dtype in (np.float32, np.float64):
        x = x + 1j * x[::-1]
    func = getattr(sp, name)
    cases = (
        [(), ((11, 14), (2, 0)), ((5, 17), (-1, 1)), ((5, -1), (0, 2))]
        if name.endswith(("2", "n"))
        else [(), (19, 0), (8, -1)]
    )
    for args in cases:
        orig = x.copy()
        reference = func(x, *args, norm=norm)
        with sp.set_backend(scipy_backend, only=True):
            check(func(x, *args, norm=norm), reference)
        dest = np.empty_like(reference, order="F")
        result = getattr(wt, name)(x, *args, norm=norm, out=dest)
        assert result is dest
        check(result, reference)
        np.testing.assert_array_equal(x, orig)


def test_scipy_keywords():
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    a = sp.fft(x=x, n=12, axis=1, workers=1, overwrite_x=False)
    b = sp.rfftn(x=x, s=(12, 8), axes=(2, 0))
    with sp.set_backend(scipy_backend, only=True):
        check(sp.fft(x=x, n=12, axis=1, workers=1, overwrite_x=False), a)
        check(sp.rfftn(x=x, s=(12, 8), axes=(2, 0)), b)
        with pytest.raises(sp._backend.ua.BackendNotImplementedError):
            sp.fft(x, plan=object())
        with pytest.raises(sp._backend.ua.BackendNotImplementedError):
            sp.fft(x, workers=2)
    with sp.set_backend(scipy_backend):
        check(sp.fft(x, workers=2), sp.fft(x, workers=1))


def test_scipy_signal():
    x = np.random.default_rng(2026).normal(size=5000)
    reference = signal.fftconvolve(x, x[:128])
    spectrum = signal.welch(x)[1]
    with sp.set_backend(scipy_backend, only=True):
        check(signal.fftconvolve(x, x[:128]), reference)
        check(signal.welch(x)[1], spectrum)


def test_reuse_and_threads():
    rng = np.random.default_rng(9)
    xs = [rng.normal(size=(3, 1024)) for _ in range(16)]
    with wt.Plan(1024, real=True) as plan:
        assert plan.n == 1024 and plan.input_dtype == np.float64
        assert plan.input_shape == (1024,) and plan.output_shape == (513,)
        assert plan.backend
        out = np.empty((3, 513), np.complex128)
        assert plan(xs[0], out=out) is out
        check(out, sp.rfft(xs[0]))
        with ThreadPoolExecutor(max_workers=4) as pool:
            for a, b in zip(pool.map(plan, xs), xs):
                check(a, sp.rfft(b))
    plan.close()
    with pytest.raises(RuntimeError):
        plan(xs[0])
    wt.clear_cache()


def test_edge_cases():
    with pytest.raises(TypeError):
        wt.rfft(np.ones(4, complex))
    with pytest.raises(ValueError):
        wt.fft([2], n=0)
    with pytest.raises(ValueError):
        wt.fftn(np.zeros((4, 4)), axes=(0, 0))
    with pytest.raises(ValueError):
        wt.Plan((2**20, 2**20))
    with pytest.raises(ValueError):
        wt.Plan(2, norm="bad")
    assert wt.fft(np.empty((0, 4))).shape == (0, 4)
    x = np.ones(17, np.complex128)
    with pytest.raises(ValueError):
        wt.fft(x, out=x)
    with pytest.raises(ValueError):
        wt.Plan(16)(x[:-1], out=x[1:])
    with pytest.raises(ValueError):
        wt.Plan(17)(x, out=np.empty(17, np.complex64))
    check(wt.ifft(wt.fft(x), norm="none"), len(x) * x)
    shifted = np.ndarray((17,), np.complex128, buffer=bytearray(17 * 16 + 1), offset=1)
    shifted[:] = np.arange(17)
    check(wt.fft(shifted), sp.fft(shifted))
    with pytest.raises(ValueError):
        _core.execute(_core.create((17,), 0, 8, -1, 1.0), shifted, x)
    with pytest.raises(ValueError):
        _core.create((17,), 7, 8, -1, 1.0)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_strided_frames(dtype):
    x = np.arange(512, dtype=dtype)
    plan = wt.Plan(32, dtype=dtype, real=True)
    for view in (
        x.real.reshape(-1, 32),
        x.real[:32][::-1],
        np.lib.stride_tricks.sliding_window_view(x.real, 32)[::5],
        np.broadcast_to(x.real[:32], (7, 32)),
    ):
        check(plan(view), sp.rfft(view))
    check(wt.fft(x.reshape(-1, 32)[::-1, ::-2]), sp.fft(x.reshape(-1, 32)[::-1, ::-2]))


@pytest.mark.parametrize("shape", [(1,), (9,), (16,), (4, 3, 5), (2, 3, 4, 6)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_hermitian_plans(shape, dtype):
    rng = np.random.default_rng(87)
    x = rng.normal(size=(9, *shape)).astype(dtype)
    axes = tuple(range(1, x.ndim))
    with wt.Plan(shape, hermitian=True, inverse=True, dtype=dtype) as inv:
        y = inv(x)
        check(y, sp.ihfftn(x, s=shape, axes=axes))
        assert y.shape[-1] == shape[-1] // 2 + 1
    with wt.Plan(shape, hermitian=True, dtype=dtype) as forward:
        check(forward(y), x)
        check(wt.hfftn(y, s=shape, axes=axes, norm="none"), x)
        with pytest.raises(ValueError):
            wt.Plan(shape, hermitian=True, real=True)
