"""Logarithmic Hankel transforms using the Mellin transform of J_mu."""

from functools import lru_cache
from math import log, pi
import warnings

import numpy as np

import whatthefft as _fft


def _special():
    try:
        import scipy.special as special
    except ImportError as exc:
        raise ImportError("Hankel transforms require whatthefft[scipy]") from exc
    return special


def _phase(mu, bias, y):
    # Integral of t**z J_mu(t) dt on the positive half-line, in log
    # form. Splitting off 2**z lets the grid offset enter as one phase.
    special = _special()
    a = (1.0 + mu + bias) / 2
    b = (1.0 + mu - bias) / 2
    return special.loggamma(a + 0.5j * y) - special.loggamma(b - 0.5j * y)


def fhtoffset(dln, mu, initial=0.0, bias=0.0):
    """Find the nearest offset with a real logarithmic Nyquist coefficient."""
    y = pi / float(dln)
    cycles = (log(2) - initial) / dln + _phase(mu, bias, y).imag / pi
    return initial + (cycles - round(cycles)) * dln


def _multipliers(n, dln, mu, offset, bias, legacy):
    y = np.arange(n // 2 + 1) * (2 * pi / (n * dln))
    with np.errstate(invalid="ignore"):
        u = np.exp(bias * log(2) + 1j * (log(2) - offset) * y + _phase(mu, bias, y))
    # The Pochhammer ratio also handles coincident gamma poles at DC.
    if not np.isfinite(u[0]):
        u[0] = 2.0**bias * _special().poch((1 + mu - bias) / 2, bias)
    if n % 2 == 0 or legacy:
        u[-1] = u[-1].real
    u.flags.writeable = False
    return u


_cached = lru_cache(maxsize=8)(_multipliers)


def _apply(a, dln, mu, offset, bias, inverse, legacy=False):
    x = np.asarray(a)
    if not x.ndim or not x.shape[-1]:
        raise ValueError("the logarithmic grid must be nonempty")
    if np.iscomplexobj(x):
        raise TypeError("the logarithmic grid must be real")
    _fft._precision(x.dtype)
    n = x.shape[-1]
    _fft._validate((n,))
    dln, mu, offset, bias = map(float, (dln, mu, offset, bias))
    if dln == 0:
        raise ValueError("dln must be nonzero")
    coefficients = _cached if n <= 2**20 else _multipliers
    u = coefficients(n, dln, mu, offset, bias, legacy)
    if bias:
        grid = dln * (np.arange(n) - (n - 1) / 2)
        x = x * np.exp(bias * (grid + offset if inverse else -grid))
    z = _fft.rfft(x)
    if (inverse and u[0] == 0) or (not inverse and not np.isfinite(u[0])):
        label = "inverse transform" if inverse else "transform"
        warnings.warn(
            f"singular {label}. Consider changing the bias.", UserWarning, stacklevel=3
        )
    if inverse:
        z[..., 1:] /= u[1:].conj()
        z[..., 0] = z[..., 0] / u[0].real if u[0].real else 0
    else:
        z[..., 1:] *= u[1:]
        z[..., 0] *= u[0].real if np.isfinite(u[0]) else 0
    y = _fft.irfft(z, n=n)[..., ::-1]
    if bias:
        y *= np.exp(bias * (grid if inverse else -(grid + offset)))
    return y


def fht(a, dln, mu, offset=0.0, bias=0.0):
    """Transform the last axis of a real, logarithmically spaced grid."""
    return _apply(a, dln, mu, offset, bias, False)


def ifht(A, dln, mu, offset=0.0, bias=0.0):
    """Reverse a logarithmic Hankel transform with the same grid settings."""
    return _apply(A, dln, mu, offset, bias, True)
