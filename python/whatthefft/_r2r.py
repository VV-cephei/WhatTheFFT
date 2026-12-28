"""Real-to-real transforms on batches and selected axes."""

from operator import index

import numpy as np

import whatthefft as _fft


def _apply(a, plan, out=None):
    if not np.iscomplexobj(a):
        return plan(a, out=out)
    # Extend the real basis linearly to complex input, as in SciPy.
    dtype = np.complex64 if plan.input_dtype.itemsize == 4 else np.complex128
    if out is None:
        out = np.empty(a.shape, dtype=dtype)
    out.real = plan(a.real)
    out.imag = plan(a.imag)
    return out


def _trig(x, family, type, s, axes, norm, inverse, orthogonalize, out):
    a = np.asarray(x)
    if out is None and a.dtype.kind == "f":
        name = ("i" if inverse else "") + family
        s = None if s is None else _fft._tuple(s)
        axes = None if axes is None else _fft._tuple(axes)
        result = _fft._trailing(a, name, s, axes, norm, index(type), orthogonalize)
        if result is not NotImplemented:
            return result
    precision = _fft._precision(a.dtype)
    sizes, axes = _fft._axes(a, s, axes)
    if not axes:
        if out is None:
            return a.copy()
        _fft._check_out(out, a.shape, a.dtype, a)
        np.copyto(out, a)
        return out
    shape = list(a.shape)
    if sizes is not None:
        for j, n in zip(axes, sizes):
            if n != -1:
                shape[j] = n
    sizes = tuple(shape[j] for j in axes)
    _fft._validate(sizes)
    shape = tuple(shape)
    dtype = precision
    if np.iscomplexobj(a):
        dtype = np.complex64 if precision is np.float32 else np.complex128
    if out is not None:
        _fft._check_out(out, shape, np.dtype(dtype), a)
    src = a
    if shape != a.shape:
        src = a[tuple(slice(n) for n in shape)]
        if shape != src.shape:
            padded = np.zeros(shape, dtype)
            padded[tuple(slice(n) for n in src.shape)] = src
            src = padded
    trailing = tuple(range(src.ndim - len(axes), src.ndim))
    factory = _fft._cached_r2r if _fft.prod(sizes) <= 2**20 else _fft.R2RPlan
    plan = factory(
        sizes,
        family,
        index(type),
        inverse=inverse,
        dtype=precision,
        norm=norm,
        orthogonalize=orthogonalize,
    )
    if axes == trailing:
        if out is not None and out.flags.c_contiguous and out.flags.aligned:
            return _apply(src, plan, out)
        src = _apply(src, plan)
    else:
        src = np.moveaxis(
            _apply(np.moveaxis(src, axes, trailing), plan), trailing, axes
        )
    if out is not None:
        np.copyto(out, src)
        return out
    return src


def _length(n):
    if n is None:
        return None
    n = index(n)
    if n < 1:
        raise ValueError("n must be positive")
    return (n,)


def dct(x, type=2, n=None, axis=-1, norm=None, *, orthogonalize=None, out=None):
    """Compute a discrete cosine transform of type I to IV along one axis."""
    return _trig(
        x, "dct", type, _length(n), (index(axis),), norm, False, orthogonalize, out
    )


def idct(x, type=2, n=None, axis=-1, norm=None, *, orthogonalize=None, out=None):
    """Invert a discrete cosine transform of type I to IV along one axis."""
    return _trig(
        x, "dct", type, _length(n), (index(axis),), norm, True, orthogonalize, out
    )


def dctn(x, type=2, s=None, axes=None, norm=None, *, orthogonalize=None, out=None):
    """Compute a discrete cosine transform of type I to IV along the selected axes."""
    return _trig(x, "dct", type, s, axes, norm, False, orthogonalize, out)


def idctn(x, type=2, s=None, axes=None, norm=None, *, orthogonalize=None, out=None):
    """Invert a discrete cosine transform of type I to IV along the selected axes."""
    return _trig(x, "dct", type, s, axes, norm, True, orthogonalize, out)


def dst(x, type=2, n=None, axis=-1, norm=None, *, orthogonalize=None, out=None):
    """Compute a discrete sine transform of type I to IV along one axis."""
    return _trig(
        x, "dst", type, _length(n), (index(axis),), norm, False, orthogonalize, out
    )


def idst(x, type=2, n=None, axis=-1, norm=None, *, orthogonalize=None, out=None):
    """Invert a discrete sine transform of type I to IV along one axis."""
    return _trig(
        x, "dst", type, _length(n), (index(axis),), norm, True, orthogonalize, out
    )


def dstn(x, type=2, s=None, axes=None, norm=None, *, orthogonalize=None, out=None):
    """Compute a discrete sine transform of type I to IV along the selected axes."""
    return _trig(x, "dst", type, s, axes, norm, False, orthogonalize, out)


def idstn(x, type=2, s=None, axes=None, norm=None, *, orthogonalize=None, out=None):
    """Invert a discrete sine transform of type I to IV along the selected axes."""
    return _trig(x, "dst", type, s, axes, norm, True, orthogonalize, out)
