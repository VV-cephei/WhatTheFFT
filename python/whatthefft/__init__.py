"""Single-threaded CPU FFTs. Leading dimensions are independent batches."""

from functools import lru_cache
from math import prod, sqrt
from operator import index

import numpy as np

from . import _core

__all__ = [
    "Plan",
    "clear_cache",
    "fft",
    "ifft",
    "rfft",
    "irfft",
    "fft2",
    "ifft2",
    "rfft2",
    "irfft2",
    "fftn",
    "ifftn",
    "rfftn",
    "irfftn",
]
__version__ = "0.1.0"


def _scale(n, inverse, norm):
    if norm == "ortho":
        return 1.0 / sqrt(n)
    if norm not in (None, "backward", "forward", "none"):
        raise ValueError("norm must be 'backward', 'forward', 'ortho', 'none' or None")
    if (inverse and norm in (None, "backward")) or (not inverse and norm == "forward"):
        return 1.0 / n
    return 1.0


def _tuple(x):
    if hasattr(x, "__index__"):
        return (index(x),)
    return tuple(map(index, x))


def _validate(shape):
    if not (
        1 <= len(shape) <= 32
        and all(0 < n <= 2**24 for n in shape)
        and prod(shape) < 2**31
    ):
        raise ValueError(
            "expected 1 to 32 lengths in [1, 2**24] and fewer than 2**31 points"
        )


def _precision(dtype):
    dtype = np.dtype(dtype)
    if dtype.kind in "biu":
        return np.float64
    if dtype.kind in "fc":
        size = dtype.itemsize // (2 if dtype.kind == "c" else 1)
        if size <= 4:
            return np.float32
        if size == 8:
            return np.float64
    raise TypeError(f"unsupported FFT dtype {dtype}")


def _empty(shape, dtype):
    if shape[-1] < 1 << 18:
        return np.empty(shape, dtype)
    # Large transforms can stream complete cache lines to an aligned output.
    width = dtype.itemsize
    size = prod(shape)
    buf = np.empty(size + 64 // width, dtype)
    offset = (-buf.ctypes.data % 64) // width
    return buf[offset : offset + size].reshape(shape)


def _check_out(out, shape, dtype, x):
    if not (
        isinstance(out, np.ndarray)
        and out.shape == shape
        and out.dtype == dtype
        and out.flags.writeable
    ):
        raise ValueError(
            f"expected a writable output with shape {shape} and dtype {dtype}"
        )
    if isinstance(x, np.ndarray) and np.shares_memory(x, out):
        raise ValueError("out must be separate from the input")


class Plan:
    """Reusable transform of one or more trailing axes.

    Pass the full spatial shape in both directions. Set real=True for
    real-to-complex or complex-to-real transforms. dtype selects precision
    (float32/complex64 or float64/complex128). The default is double.

    With norm='backward' only the inverse divides by the transform size.
    'forward' scales the forward transform, 'ortho' uses symmetric scaling,
    and 'none' leaves both directions unscaled. Supplying out avoids output
    allocation. Plans own their workspace and serialize concurrent calls.
    """

    __slots__ = (
        "_handle",
        "_shape",
        "_inverse",
        "_norm",
        "_input_shape",
        "_output_shape",
        "_input_dtype",
        "_output_dtype",
    )

    def __init__(
        self, n, *, inverse=False, real=False, dtype=np.float64, norm="backward"
    ):
        shape = _tuple(n)
        _validate(shape)
        if not all(isinstance(flag, (bool, np.bool_)) for flag in (inverse, real)):
            raise TypeError("inverse and real must be booleans")
        single = _precision(dtype) is np.float32
        scalar = np.dtype(np.float32 if single else np.float64)
        complex_ = np.dtype(np.complex64 if single else np.complex128)
        compact = shape[:-1] + (shape[-1] // 2 + 1,)
        self._input_shape = compact if real and inverse else shape
        self._output_shape = compact if real and not inverse else shape
        self._input_dtype = scalar if real and not inverse else complex_
        self._output_dtype = scalar if real and inverse else complex_
        self._shape = shape
        self._inverse = bool(inverse)
        self._norm = norm
        kind = (2 if inverse else 1) if real else 0
        self._handle = _core.create(
            shape,
            kind,
            scalar.itemsize,
            1 if inverse else -1,
            _scale(prod(shape), inverse, norm),
        )

    @property
    def n(self):
        return self._shape[0] if len(self._shape) == 1 else self._shape

    @property
    def shape(self):
        return self._shape

    @property
    def inverse(self):
        return self._inverse

    @property
    def norm(self):
        return self._norm

    @property
    def input_shape(self):
        return self._input_shape

    @property
    def output_shape(self):
        return self._output_shape

    @property
    def input_dtype(self):
        return self._input_dtype

    @property
    def output_dtype(self):
        return self._output_dtype

    @property
    def batch_width(self):
        """Number of independent rows in a preferred SIMD group."""
        handle = self._handle
        if handle is None:
            raise RuntimeError("plan is closed")
        return _core.batch_width(handle)

    @property
    def backend(self):
        handle = self._handle
        if handle is None:
            raise RuntimeError("plan is closed")
        return _core.backend(handle)

    def __call__(self, x, out=None):
        """Transform all trailing arrays of the planned shape."""
        handle = self._handle
        if handle is None:
            raise RuntimeError("plan is closed")
        if self._input_dtype.kind == "f" and np.iscomplexobj(x):
            raise TypeError("a real forward transform requires real input")
        rank = len(self._shape)
        src = np.asarray(x, dtype=self._input_dtype)
        if (rank != 1 or src.ndim > 2) and not src.flags.c_contiguous:
            src = np.ascontiguousarray(src)
        if src.shape[-rank:] != self._input_shape:
            raise ValueError(f"expected trailing dimensions {self._input_shape}")
        if not src.flags.aligned:
            src = src.copy()
        shape = src.shape[:-rank] + self._output_shape
        if out is None:
            out = _empty(shape, self._output_dtype)
        else:
            _check_out(out, shape, self._output_dtype, x)
            if not (out.flags.c_contiguous and out.flags.aligned):
                raise ValueError("plan output must be contiguous and aligned")
        _core.execute(handle, src, out)
        return out

    def close(self):
        """Release the workspace after any pending calls finish."""
        self._handle = None

    def __enter__(self):
        if self._handle is None:
            raise RuntimeError("plan is closed")
        return self

    def __exit__(self, *args):
        self.close()


_cached = lru_cache(maxsize=8)(Plan)


def clear_cache():
    """Release convenience plans. Explicit Plan instances are unaffected."""
    _cached.cache_clear()


def _transform(x, s, axes, norm, out, inverse, real):
    a = np.asarray(x)
    dtype = _precision(a.dtype)
    if real and not inverse and a.dtype.kind == "c":
        raise TypeError("a real forward transform requires real input")
    sizes = None if s is None else _tuple(s)
    if axes is None:
        rank = a.ndim if sizes is None else len(sizes)
        if rank > a.ndim:
            raise ValueError("too many transform axes")
        axes = tuple(range(a.ndim - rank, a.ndim))
    else:
        axes = _tuple(axes)
        if any(d < -a.ndim or d >= a.ndim for d in axes):
            raise ValueError("transform axis out of range")
        axes = tuple(d % a.ndim for d in axes)
        if len(set(axes)) != len(axes):
            raise ValueError("transform axes must be unique")
    rank = len(axes)
    if sizes is not None and len(sizes) != rank:
        raise ValueError("shape and axes must have equal length")
    if not rank:
        if real:
            raise ValueError("real transforms require at least one axis")
        if out is not None:
            _check_out(out, a.shape, a.dtype, a)
            np.copyto(out, a)
            return out
        return a.copy()
    trailing = tuple(range(a.ndim - rank, a.ndim))
    src = a if axes == trailing else np.moveaxis(a, axes, trailing)
    shape = list(src.shape[-rank:])
    if real and inverse:
        shape[-1] = 2 * (shape[-1] - 1)
    if sizes is not None:
        shape = [size if size != -1 else orig for size, orig in zip(sizes, shape)]
    shape = tuple(shape)
    _validate(shape)
    factory = _cached if prod(shape) <= 2**20 else Plan
    plan = factory(shape, inverse=inverse, real=real, dtype=dtype, norm=norm)
    # Crop before padding to avoid unnecessary intermediate dimensions.
    if src.shape[-rank:] != plan.input_shape:
        src = src[(...,) + tuple(slice(n) for n in plan.input_shape)]
        if src.shape[-rank:] != plan.input_shape:
            padded = np.zeros(src.shape[:-rank] + plan.input_shape, plan.input_dtype)
            padded[(...,) + tuple(slice(n) for n in src.shape[-rank:])] = src
            src = padded
    if out is not None:
        target = list(a.shape)
        for d, n in zip(axes, plan.output_shape):
            target[d] = n
        _check_out(out, tuple(target), plan.output_dtype, a)
        if axes == trailing and out.flags.c_contiguous and out.flags.aligned:
            return plan(src, out)
    result = plan(src)
    if axes != trailing:
        result = np.moveaxis(result, trailing, axes)
    if out is not None:
        np.copyto(out, result)
        return out
    return result


_NATIVE_PRECISIONS = {
    np.dtype(np.float32): np.float32,
    np.dtype(np.float64): np.float64,
    np.dtype(np.complex64): np.float32,
    np.dtype(np.complex128): np.float64,
}


def _last(x, n, norm, inverse, real):
    # Natural shapes need no crop, transpose or promotion. The native binding
    # still checks the shape, dtype, alignment and separate writable output.
    if x.ndim and x.flags.c_contiguous and x.flags.aligned:
        size = x.shape[-1]
        if n is None:
            n = 2 * (size - 1) if real and inverse else size
        if (
            0 < n <= 2**20
            and (n // 2 + 1 if real and inverse else n) == size
            and x.dtype.kind == ("f" if real and not inverse else "c")
            and x.dtype in _NATIVE_PRECISIONS
        ):
            plan = _cached(
                (n,),
                inverse=inverse,
                real=real,
                dtype=_NATIVE_PRECISIONS[x.dtype],
                norm=norm,
            )
            result = _empty(x.shape[:-1] + plan._output_shape, plan._output_dtype)
            _core.execute(plan._handle, x, result)
            return result
    return NotImplemented


def _one(x, n, axis, norm, out, inverse, real):
    size = None if n is None else (index(n),)
    if size and size[0] < 1:
        raise ValueError("n must be positive")
    axis = index(axis)
    if type(x) is np.ndarray and out is None and axis in (-1, x.ndim - 1):
        result = _last(x, None if size is None else size[0], norm, inverse, real)
        if result is not NotImplemented:
            return result
    return _transform(x, size, (axis,), norm, out, inverse, real)


def fft(x, n=None, axis=-1, norm=None, *, out=None):
    """Compute the one-dimensional complex forward FFT."""
    return _one(x, n, axis, norm, out, False, False)


def ifft(x, n=None, axis=-1, norm=None, *, out=None):
    """Compute the one-dimensional complex inverse FFT."""
    return _one(x, n, axis, norm, out, True, False)


def rfft(x, n=None, axis=-1, norm=None, *, out=None):
    """Transform a real signal to its nonnegative-frequency bins."""
    return _one(x, n, axis, norm, out, False, True)


def irfft(x, n=None, axis=-1, norm=None, *, out=None):
    """Recover a real signal. Pass n explicitly for odd original lengths."""
    return _one(x, n, axis, norm, out, True, True)


def fftn(x, s=None, axes=None, norm=None, *, out=None):
    """Compute an N-dimensional complex forward FFT."""
    return _transform(x, s, axes, norm, out, False, False)


def ifftn(x, s=None, axes=None, norm=None, *, out=None):
    """Compute an N-dimensional complex inverse FFT."""
    return _transform(x, s, axes, norm, out, True, False)


def rfftn(x, s=None, axes=None, norm=None, *, out=None):
    """Transform real data, compressing the last transformed axis."""
    return _transform(x, s, axes, norm, out, False, True)


def irfftn(x, s=None, axes=None, norm=None, *, out=None):
    """Recover real data. Specify s for odd final transformed lengths."""
    return _transform(x, s, axes, norm, out, True, True)


def fft2(x, s=None, axes=(-2, -1), norm=None, *, out=None):
    """Compute a two-dimensional complex forward FFT."""
    return fftn(x, s, axes, norm, out=out)


def ifft2(x, s=None, axes=(-2, -1), norm=None, *, out=None):
    """Compute a two-dimensional complex inverse FFT."""
    return ifftn(x, s, axes, norm, out=out)


def rfft2(x, s=None, axes=(-2, -1), norm=None, *, out=None):
    """Compute a two-dimensional real forward FFT."""
    return rfftn(x, s, axes, norm, out=out)


def irfft2(x, s=None, axes=(-2, -1), norm=None, *, out=None):
    """Compute a two-dimensional real inverse FFT."""
    return irfftn(x, s, axes, norm, out=out)
