"""Padding helpers for the supported range of native transform lengths."""

from bisect import bisect_left, bisect_right
from functools import lru_cache
from operator import index


@lru_cache(maxsize=2)
def _lengths(real):
    values = [1]
    # Match the SciPy padding convention. A valid FFT length can have
    # any factors, and a shorter exact transform may well be faster.
    for prime in (2, 3, 5) if real else (2, 3, 5, 7, 11):
        for base in values.copy():
            v = base * prime
            while v <= 2**24:
                values.append(v)
                v *= prime
    return (0, *sorted(values))


def _target(n):
    n = index(n)
    if not 0 <= n <= 2**24:
        raise ValueError("target must be between zero and 2**24")
    return n


def next_fast_len(target, real=False):
    """Smallest smooth length at least target, up to the native length limit."""
    values = _lengths(bool(real))
    return values[bisect_left(values, _target(target))]


def prev_fast_len(target, real=False):
    """Largest smooth length no greater than target, or zero for target zero."""
    values = _lengths(bool(real))
    return values[bisect_right(values, _target(target)) - 1]
