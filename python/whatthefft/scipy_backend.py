"""Opt-in SciPy FFT backend.

from scipy import fft
from whatthefft import scipy_backend
with fft.set_backend(scipy_backend, only=True):
    spectrum = fft.rfft(samples)
"""

import numpy as np
import scipy.fft as _scipy

import whatthefft as _fft

__ua_domain__ = "numpy.scipy.fft"
_functions = {name: getattr(_fft, name) for name in _fft.__all__ if "fft" in name}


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
    if (
        plan is not None
        or (workers if workers is not None else _scipy.get_workers()) != 1
    ):
        return NotImplemented
    if not isinstance(x, (np.ndarray, list, tuple)) or hasattr(
        x, "__cuda_array_interface__"
    ):
        return NotImplemented
    if norm not in (None, "backward", "forward", "ortho"):
        raise ValueError("invalid SciPy FFT normalization")
    a = np.asarray(x)
    try:
        _fft._precision(a.dtype)
    except TypeError:
        return NotImplemented
    if name.endswith("2") and axes is None:
        # SciPy distinguishes explicitly passing axes=None from omitting it.
        name = name[:-1] + "n"
    return _functions[name](a, lengths, axes, norm)


def __ua_function__(method, args, kwargs):
    name = method.__name__
    if name not in _functions:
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
        elif len(args) < 3:
            kwargs["axes"] = -1
    return _call(name, *args, **kwargs)
