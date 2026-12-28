"""Opt-in SciPy FFT backend.

from scipy import fft
from whatthefft import scipy_backend
with fft.set_backend(scipy_backend, only=True):
    spectrum = fft.rfft(samples)
"""

from operator import index

import numpy as np
import scipy.fft as _scipy
from scipy import __version__ as _version

import whatthefft as _fft

__ua_domain__ = "numpy.scipy.fft"
_release = tuple(map(int, _version.split(".")[:2]))
_legacy_sine = _release < (1, 12)
_functions = {name: getattr(_fft, name) for name in _fft._FOURIER_NAMES}


def _supported(x, workers, norm):
    if (workers if workers is not None else _scipy.get_workers()) != 1:
        return NotImplemented
    if not isinstance(x, (np.ndarray, list, tuple)) or hasattr(
        x, "__cuda_array_interface__"
    ):
        return NotImplemented
    if norm not in (None, "backward", "forward", "ortho"):
        raise ValueError("invalid SciPy FFT normalization")
    if type(x) is np.ndarray and x.dtype in _fft._NATIVE_PRECISIONS:
        return x
    a = np.asarray(x)
    try:
        _fft._precision(a.dtype)
    except TypeError:
        return NotImplemented
    return a


def _dimensions(name, lengths, axes):
    if name.endswith(("n", "2")):
        return None if lengths is None else _fft._tuple(
            lengths
        ), None if axes is None else _fft._tuple(axes)
    return None if lengths is None else (index(lengths),), (index(axes),)


def _trig(
    name,
    x,
    type=2,
    lengths=None,
    axes=None,
    norm=None,
    overwrite_x=False,
    workers=None,
    orthogonalize=None,
):
    a = _supported(x, workers, norm)
    if a is NotImplemented:
        return NotImplemented
    sizes, dims = _dimensions(name, lengths, axes)
    if name.endswith("n"):
        lengths, axes = sizes, dims
    if not _legacy_sine and a.dtype.kind == "f":
        result = _fft._trailing(
            a,
            name,
            sizes,
            dims,
            norm,
            index(type),
            orthogonalize,
        )
        if result is not NotImplemented:
            return result
    # SciPy 1.9 through 1.18 use the norm default on both components
    # of complex input, even if an explicit endpoint flag was supplied.
    if np.iscomplexobj(a):
        orthogonalize = None
    weighted = norm == "ortho" if orthogonalize is None else bool(orthogonalize)
    if _legacy_sine and "dst" in name and type in (2, 3) and weighted:
        # Before SciPy 1.12 the DST-II/III endpoint was the first
        # coefficient. The ordinary definition uses the last.
        _, dims = _fft._axes(a, lengths, axes)
        before = (type == 3) != name.startswith("i")
        if before:
            a = a.astype(a.dtype if np.iscomplexobj(a) else _fft._precision(a.dtype))
            for dim in dims:
                np.moveaxis(a, dim, -1)[..., :1] *= np.sqrt(2)
        result = getattr(_fft, name)(a, type, lengths, axes, norm, orthogonalize=False)
        if not before:
            for dim in dims:
                np.moveaxis(result, dim, -1)[..., :1] /= np.sqrt(2)
        return result
    return getattr(_fft, name)(
        a, type, lengths, axes, norm, orthogonalize=orthogonalize
    )


def _call(
    name,
    x,
    lengths=None,
    axes=None,
    norm=None,
    overwrite_x=False,
    workers=None,
    *,
    plan=None,
):
    if plan is not None:
        return NotImplemented
    a = _supported(x, workers, norm)
    if a is NotImplemented:
        return NotImplemented
    if name.endswith("2") and axes is None:
        # SciPy distinguishes explicitly passing axes=None from omitting it.
        name = name[:-1] + "n"
    sizes, dims = _dimensions(name, lengths, axes)
    result = _fft._trailing(a, name, sizes, dims, norm)
    if name.endswith(("2", "n")):
        lengths, axes = sizes, dims
    if result is not NotImplemented:
        return result
    return _functions[name](a, lengths, axes, norm)


def _hankel(x, dln, mu, offset=0.0, bias=0.0, *, inverse):
    a = _supported(x, None, None)
    if a is NotImplemented:
        return NotImplemented
    # Before 1.15 the highest positive frequency was treated as real
    # even on odd grids, where it has a distinct negative partner.
    return _fft._hankel._apply(
        a, dln, mu, offset, bias, inverse, legacy=_release < (1, 15)
    )


def __ua_function__(method, args, kwargs):
    name = method.__name__
    if name in ("fht", "ifht"):
        inverse = name == "ifht"
        if not args:
            kwargs = kwargs.copy()
            args = (kwargs.pop("A" if inverse else "a"),)
        return _hankel(*args, **kwargs, inverse=inverse)
    trig = name in _fft._R2R_NAMES
    if not trig and name not in _functions:
        return NotImplemented
    kwargs = kwargs.copy()
    if name.endswith(("2", "n")):
        if "s" in kwargs:
            kwargs["lengths"] = kwargs.pop("s")
        if len(args) < 3 and name.endswith("2"):
            kwargs.setdefault("axes", (-2, -1))
    else:
        if "n" in kwargs:
            kwargs["lengths"] = kwargs.pop("n")
        if "axis" in kwargs:
            kwargs["axes"] = kwargs.pop("axis")
        elif len(args) < (4 if trig else 3):
            kwargs["axes"] = -1
    return (_trig if trig else _call)(name, *args, **kwargs)
