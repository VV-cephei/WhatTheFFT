"""Cosine and sine basis, endpoint weights, and strict SciPy dispatch."""

import numpy as np
import pytest
from scipy import fft as sp

import whatthefft as wt
from whatthefft import _core, scipy_backend


def close(x, y):
    assert x.dtype == y.dtype and x.shape == y.shape
    tol = 80 * np.finfo(x.dtype).eps
    np.testing.assert_allclose(x, y, rtol=tol, atol=tol * max(1, np.max(abs(y))))


def reference(fn, x, **options):
    # Define the DST endpoint independently of SciPy's changing convention.
    if np.iscomplexobj(x):
        return reference(fn, x.real, **options) + 1j * reference(fn, x.imag, **options)
    kind = options["type"]
    weight = options.get("orthogonalize")
    if weight is None:
        weight = options.get("norm") == "ortho"
    if "dst" not in fn.__name__ or kind not in (2, 3) or not weight:
        return fn(x, **options)
    before = (kind == 3) != fn.__name__.startswith("i")
    axes = options.get("axes", (options.get("axis", -1),))
    sizes = options.get("s", tuple(options.get("n", x.shape[d]) for d in axes))
    options["orthogonalize"] = False
    if before:
        x = x.copy()
        for d, n in zip(axes, sizes):
            if n <= x.shape[d]:
                np.moveaxis(x, d, -1)[..., n - 1] *= np.sqrt(2)
    result = fn(x, **options)
    if not before:
        for d in axes:
            np.moveaxis(result, d, -1)[..., -1] /= np.sqrt(2)
    return result


@pytest.mark.parametrize("name", wt._R2R_NAMES)
@pytest.mark.parametrize("kind", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("norm", [None, "forward", "ortho"])
def test_real_basis(name, kind, dtype, norm):
    rng = np.random.default_rng(8139)
    x = rng.normal(size=(6, 14, 11)).astype(dtype)
    if np.iscomplexobj(x):
        x.imag = rng.normal(size=x.shape)
    x = x[::-2, :, ::-1]
    original = x.copy()
    scipy_fn = getattr(sp, name)
    for orthogonalize in [True, False, None]:
        options = dict(type=kind, norm=norm, orthogonalize=orthogonalize)
        if name.endswith("n"):
            options.update(s=(17, 8), axes=(2, 1))
        else:
            options.update(axis=1, n=15)
        ref = scipy_fn(x, **options)
        with sp.set_backend(scipy_backend, only=True):
            close(scipy_fn(x=x, workers=1, overwrite_x=True, **options), ref)
        # The direct API applies explicit endpoint weights separately to
        # both components, even if the installed SciPy ignores the flag.
        ref = reference(scipy_fn, x, **options)
        target = np.empty(ref.shape, ref.dtype)[::-1]
        assert getattr(wt, name)(x, out=target, **options) is target
        close(target, ref)
    np.testing.assert_array_equal(x, original)


@pytest.mark.parametrize("family", ["dct", "dst"])
@pytest.mark.parametrize("kind", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_reuse(family, kind, dtype):
    rng = np.random.default_rng(12)
    for n in (1, 2, 3, 6, 7, 15, 16, 45, 128, 255, 391, 480, 782, 1024, 1201, 1536):
        if n == 1 and family == "dct" and kind == 1:
            continue
        x = rng.normal(size=(3, n)).astype(dtype)
        f = getattr(sp, family)
        for norm in ("backward", "ortho"):
            with wt.R2RPlan(n, family, kind, dtype=dtype, norm=norm) as plan:
                assert plan.input_shape == plan.output_shape == (n,)
                assert plan.input_dtype == plan.output_dtype == np.dtype(dtype)
                assert plan.batch_width >= 1 and plan.backend
                y = np.empty_like(x)
                for data in (x, x[::-1, ::-1], np.zeros_like(x)):
                    assert plan(data, out=y) is y
                    close(y, reference(f, data, type=kind, norm=norm))
                z = plan(x)
            with pytest.raises(RuntimeError):
                plan(x)
            inverse = wt.R2RPlan(n, family, kind, inverse=True, dtype=dtype, norm=norm)
            close(inverse(z), x)


@pytest.mark.parametrize("family", ["dct", "dst"])
@pytest.mark.parametrize("kind", [1, 2, 3, 4])
def test_direct_matrices(family, kind):
    # Independent definitions of the unscaled forward bases.
    for n in [5, 8]:
        j = np.arange(n)[None, :]
        k = j.T
        if family == "dct":
            if kind == 1:
                matrix = 2 * np.cos(np.pi * j * k / (n - 1))
                matrix[:, [0, -1]] /= 2
            elif kind == 2:
                matrix = 2 * np.cos(np.pi * (j + 0.5) * k / n)
            elif kind == 3:
                matrix = 2 * np.cos(np.pi * j * (k + 0.5) / n)
                matrix[:, 0] /= 2
            else:
                matrix = 2 * np.cos(np.pi * (j + 0.5) * (k + 0.5) / n)
        else:
            if kind == 1:
                matrix = 2 * np.sin(np.pi * (j + 1) * (k + 1) / (n + 1))
            elif kind == 2:
                matrix = 2 * np.sin(np.pi * (j + 0.5) * (k + 1) / n)
            elif kind == 3:
                matrix = 2 * np.sin(np.pi * (j + 1) * (k + 0.5) / n)
                matrix[:, -1] /= 2
            else:
                matrix = 2 * np.sin(np.pi * (j + 0.5) * (k + 0.5) / n)
        op = getattr(wt, family)
        close(op(np.eye(n), type=kind, axis=0), matrix)
        q = op(np.eye(n), type=kind, norm="ortho")
        close(q @ q.T, np.eye(n))


def test_shapes_and_errors():
    a = np.arange(21, dtype=np.int16).reshape(3, 7)
    close(wt.dctn(a, s=(-1, 9)), sp.dctn(a, s=(-1, 9)))
    np.testing.assert_array_equal(wt.dstn(a, axes=()), a)
    ref = sp.idst(a, 3, 5, 0, "ortho", False, 1, False)
    with sp.set_backend(scipy_backend, only=True):
        close(sp.idst(a, 3, 5, 0, "ortho", False, 1, False), ref)
        with pytest.raises(sp._backend.ua.BackendNotImplementedError):
            sp.dctn(a, workers=2)
    with pytest.raises(ValueError):
        wt.dct([2], type=1)
    with pytest.raises(ValueError):
        wt.dst(a, n=-1)
    with pytest.raises(ValueError):
        wt.dst(a, type=0)
    with pytest.raises(ValueError):
        wt.dstn(a, axes=(0, 0))
    with pytest.raises(ValueError):
        wt.dct(np.empty((2, 3)), out=np.empty((3, 2)))
    with pytest.raises(ValueError):
        wt.R2RPlan(1 << 24, "dst", 1)
    with pytest.raises(ValueError):
        _core.create_r2r((65536, 65536), 1, 8, -1, 1.0, 1)
    with pytest.raises(ValueError):
        _core.create_r2r((3,), 9, 8, -1, 1.0, 1)
    real = a.astype(np.float64)
    with pytest.raises(ValueError):
        wt.dst(real, out=real)
    wt.clear_cache()


@pytest.mark.parametrize("family", ["dct", "dst"])
@pytest.mark.parametrize("kind", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_multiaxis_plan(family, kind, dtype):
    shape = (3, 18, 7)
    rng = np.random.default_rng(703)
    x = rng.standard_normal((2, *shape)).astype(dtype)
    fn = getattr(sp, family + "n")
    forward = wt.R2RPlan(shape, family, kind, dtype=dtype)
    inverse = wt.R2RPlan(shape, family, kind, dtype=dtype, inverse=True)
    expected = fn(x, type=kind, axes=(1, 2, 3))
    wt.clear_cache()
    close(forward(x), expected)
    close(inverse(expected), x)
    forward.close()
    with pytest.raises(RuntimeError):
        forward(x)
    # Non-trailing axes and one-shot iterables must survive a cache miss.
    data = x[..., ::-1]
    options = dict(type=kind, s=(19, 5), axes=(2, 0))
    expected = fn(data, **options)
    fn_wt = getattr(wt, family + "n")
    close(fn_wt(data, type=kind, s=iter((19, 5)), axes=iter((2, 0))), expected)
    with sp.set_backend(scipy_backend, only=True):
        close(fn(data, **options), expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [17, 19, 21, 23, 27, 81, 109, 155, 459])
def test_odd_type_four(dtype, n):
    # Exercise the centered permutation in all four odd classes modulo 8.
    rng = np.random.default_rng(11 * n)
    x = rng.normal(size=(17, n)).astype(dtype)
    x[0, :] = 0
    x[0, n // 2] = 1
    for name in ("dct", "dst", "idct", "idst"):
        for norm in ("backward", "ortho"):
            close(
                getattr(wt, name)(x, type=4, norm=norm),
                getattr(sp, name)(x, type=4, norm=norm),
            )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", [1, 2, 3, 4])
def test_grouped_basis_axes(dtype, kind):
    rng = np.random.default_rng(29)
    x = rng.normal(size=(2, 54, 81)).astype(dtype)
    for name in ("dctn", "idctn", "dstn", "idstn"):
        options = dict(type=kind, axes=(-2, -1), norm="ortho")
        close(
            getattr(wt, name)(x, **options), reference(getattr(sp, name), x, **options)
        )
