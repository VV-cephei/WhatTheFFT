"""Single-threaded CPU FFTs. Leading dimensions are independent batches."""

from functools import lru_cache
from math import prod, sqrt
from operator import index

import numpy as np

from numpy.fft import fftfreq, fftshift, ifftshift, rfftfreq

from . import _core, _hankel, _r2r
from ._hankel import fht, fhtoffset, ifht
from ._lengths import next_fast_len, prev_fast_len

_FOURIER_NAMES = (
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
    "hfft",
    "ihfft",
    "hfft2",
    "ihfft2",
    "hfftn",
    "ihfftn",
)
dct, idct, dctn, idctn = _r2r.dct, _r2r.idct, _r2r.dctn, _r2r.idctn
dst, idst, dstn, idstn = _r2r.dst, _r2r.idst, _r2r.dstn, _r2r.idstn
_R2R_NAMES = ("dct", "idct", "dctn", "idctn", "dst", "idst", "dstn", "idstn")
__all__ = [
    "fftfreq",
    "rfftfreq",
    "fftshift",
    "ifftshift",
    "next_fast_len",
    "prev_fast_len",
    "fht",
    "ifht",
    "fhtoffset",
    "Plan",
    "R2RPlan",
    "clear_cache",
    *_FOURIER_NAMES,
    *_R2R_NAMES,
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
    real-to-complex or complex-to-real transforms. Set hermitian=True for
    a compact Hermitian signal and a real spectrum. dtype selects precision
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
        self,
        n,
        *,
        inverse=False,
        real=False,
        hermitian=False,
        dtype=np.float64,
        norm="backward",
    ):
        shape = _tuple(n)
        _validate(shape)
        if not all(
            isinstance(flag, (bool, np.bool_)) for flag in (inverse, real, hermitian)
        ):
            raise TypeError("inverse, real and hermitian must be booleans")
        if real and hermitian:
            raise ValueError("choose either real or hermitian")
        single = _precision(dtype) is np.float32
        scalar = np.dtype(np.float32 if single else np.float64)
        complex_ = np.dtype(np.complex64 if single else np.complex128)
        compact = shape[:-1] + (shape[-1] // 2 + 1,)
        real_in = (real and not inverse) or (hermitian and inverse)
        real_out = (real and inverse) or (hermitian and not inverse)
        self._input_shape = compact if real_out else shape
        self._output_shape = compact if real_in else shape
        self._input_dtype = scalar if real_in else complex_
        self._output_dtype = scalar if real_out else complex_
        self._shape = shape
        self._inverse = bool(inverse)
        self._norm = norm
        kind = (2 if inverse else 1) if real else 0
        if hermitian:
            kind = 4 if inverse else 3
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
            raise TypeError("this transform requires real input")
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


class R2RPlan(Plan):
    """A reusable DCT or DST over one or more trailing real axes.

    transform is 'dct' or 'dst' and type is 1, 2, 3 or 4. Use the same
    type with inverse=True to undo the forward transform. By default,
    endpoint weights are enabled only for norm='ortho'.
    """

    __slots__ = ()

    def __init__(
        self,
        n,
        transform="dct",
        type=2,
        *,
        inverse=False,
        dtype=np.float64,
        norm="backward",
        orthogonalize=None,
    ):
        shape, type = _tuple(n), index(type)
        _validate(shape)
        if not isinstance(inverse, (bool, np.bool_)):
            raise TypeError("inverse must be a boolean")
        if transform not in ("dct", "dst") or not 1 <= type <= 4:
            raise ValueError("expected 'dct' or 'dst' and type 1 to 4")
        if orthogonalize is None:
            orthogonalize = norm == "ortho"
        elif not isinstance(orthogonalize, (bool, np.bool_, int, np.integer)):
            raise TypeError("orthogonalize must be a boolean or None")
        length = 1
        for size in shape:
            period = 2 * size
            if type == 1:
                period += 2 if transform == "dst" else -2
                if not period:
                    raise ValueError("DCT-I requires at least two points")
            if type == 1 and period > 2**24:
                raise ValueError("extended transform length exceeds 2**24")
            length *= period
        self._shape = self._input_shape = self._output_shape = shape
        self._input_dtype = self._output_dtype = np.dtype(_precision(dtype))
        self._inverse = bool(inverse)
        self._norm = norm
        basis = type + (4 if transform == "dst" else 0)
        self._handle = _core.create_r2r(
            self._shape,
            basis,
            self._input_dtype.itemsize,
            1 if inverse else -1,
            _scale(length, inverse, norm),
            int(bool(orthogonalize)),
        )


_tensor_pool = lru_cache(maxsize=1)(_core.tensor_pool)
_cached = lru_cache(maxsize=8)(Plan)
_cached_r2r = lru_cache(maxsize=8)(R2RPlan)


def clear_cache():
    """Release convenience plans. Explicit Plan instances are unaffected."""
    _tensor_pool.cache_clear()
    _cached.cache_clear()
    _cached_r2r.cache_clear()
    _hankel._cached.cache_clear()
    _trailing_plan.cache_clear()


def _axes(a, s, axes):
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
    return sizes, axes


def _transform(x, s, axes, norm, out, inverse, real, hermitian=False):
    a = np.asarray(x)
    dtype = _precision(a.dtype)
    real_in = (real and not inverse) or (hermitian and inverse)
    real_out = (real and inverse) or (hermitian and not inverse)
    if real_in and a.dtype.kind == "c":
        raise TypeError("this transform requires real input")
    sizes, axes = _axes(a, s, axes)
    rank = len(axes)
    if not rank:
        if real or hermitian:
            raise ValueError("real and Hermitian transforms require at least one axis")
        if out is not None:
            _check_out(out, a.shape, a.dtype, a)
            np.copyto(out, a)
            return out
        return a.copy()
    trailing = tuple(range(a.ndim - rank, a.ndim))
    src = a if axes == trailing else np.moveaxis(a, axes, trailing)
    shape = list(src.shape[-rank:])
    # SciPy expands compact input only when the full shape is omitted.
    # An explicit -1 keeps the input axis length, even for C2R and H2R.
    if real_out and sizes is None:
        shape[-1] = 2 * (shape[-1] - 1)
    if sizes is not None:
        shape = [size if size != -1 else orig for size, orig in zip(sizes, shape)]
    shape = tuple(shape)
    _validate(shape)
    factory = _cached if prod(shape) <= 2**20 else Plan
    plan = factory(
        shape, inverse=inverse, real=real, hermitian=hermitian, dtype=dtype, norm=norm
    )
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


@lru_cache(maxsize=8)
def _trailing_plan(name, shape, dtype, sizes, axes, norm, kind, orthogonalize):
    # Cache a decision and a plan, never an input or output array. An
    # adapter supplies validated scalar or tuple arguments. Axis
    # permutations and multidimensional padding use the general path.
    rank = (len(shape) if sizes is None else len(sizes)) if axes is None else len(axes)
    if not 1 <= rank <= len(shape):
        return None
    if axes is not None and axes not in (
        tuple(range(-rank, 0)),
        tuple(range(len(shape) - rank, len(shape))),
    ):
        return None
    original = shape[-rank:]
    target = original if sizes is None else sizes
    if (
        len(target) != rank
        or any(n <= 0 for n in target)
        or dtype not in _NATIVE_PRECISIONS
    ):
        return None
    inverse = name.startswith("i")
    if name in _R2R_NAMES:
        if target != original or dtype.kind != "f" or prod(target) > 2**20:
            return None
        plan = R2RPlan(
            target,
            "dst" if "dst" in name else "dct",
            kind,
            inverse=inverse,
            dtype=dtype,
            norm=norm,
            orthogonalize=orthogonalize,
        )
    else:
        real = "rfft" in name
        hermitian = "hfft" in name
        if (real and inverse) or (hermitian and not inverse):
            if sizes is None:
                target = original[:-1] + (2 * (original[-1] - 1),)
        real_input = (real and not inverse) or (hermitian and inverse)
        if not 0 < prod(target) <= 2**20 or (real_input and dtype.kind == "c"):
            return None
        expected = (
            target[:-1] + (target[-1] // 2 + 1,)
            if (real and inverse) or (hermitian and not inverse)
            else target
        )
        if rank > 1 and expected != original:
            return None
        plan = Plan(
            target,
            inverse=inverse,
            real=real,
            hermitian=hermitian,
            dtype=dtype,
            norm=norm,
        )
    batch = shape[:-rank]
    return (
        plan._handle,
        batch + plan._output_shape,
        plan._output_dtype,
        batch + plan._input_shape,
        plan._input_dtype,
        rank,
    )


def _trailing(x, name, sizes, axes, norm, kind=0, orthogonalize=None):
    entry = _trailing_plan(
        name, x.shape, x.dtype, sizes, axes, norm, kind, orthogonalize
    )
    if entry is None:
        return NotImplemented
    handle, shape, dtype, expected, input_dtype, rank = entry
    if x.shape != expected:
        n = expected[-1]
        if x.shape[-1] >= n:
            x = x[..., :n]
        else:
            padded = np.zeros(expected, input_dtype)
            padded[..., : x.shape[-1]] = x
            x = padded
    if x.dtype != input_dtype:
        x = np.ascontiguousarray(x, dtype=input_dtype)
    elif not x.flags.c_contiguous:
        # A windowed real signal can be a view into interleaved samples.
        # For a single transform axis, the binding can gather one SIMD group
        # at a time. Flatten only uniformly spaced rows, without a copy.
        if (
            rank == 1
            and x.flags.aligned
            and x.strides[-1] in (x.itemsize, 2 * x.itemsize)
            and all(
                x.strides[j] == x.shape[j + 1] * x.strides[j + 1]
                for j in range(x.ndim - 2)
            )
        ):
            if x.ndim > 2:
                x = x.reshape(-1, x.shape[-1])
        else:
            x = np.ascontiguousarray(x)
    if not x.flags.aligned:
        x = x.copy()
    result = _empty(shape, dtype)
    _core.execute(handle, x, result)
    return result


def _last(x, n, norm, inverse, real, hermitian=False):
    # Natural shapes need no crop, transpose or promotion. The native binding
    # still checks the shape, dtype, alignment and separate writable output.
    if x.ndim and x.flags.c_contiguous and x.flags.aligned:
        size = x.shape[-1]
        real_out = (real and inverse) or (hermitian and not inverse)
        if n is None:
            n = 2 * (size - 1) if real_out else size
        if (
            0 < n <= 2**20
            and (n // 2 + 1 if real_out else n) == size
            and x.dtype.kind == ("f" if (real or hermitian) and not real_out else "c")
            and x.dtype in _NATIVE_PRECISIONS
        ):
            plan = _cached(
                (n,),
                inverse=inverse,
                real=real,
                hermitian=hermitian,
                dtype=_NATIVE_PRECISIONS[x.dtype],
                norm=norm,
            )
            result = _empty(x.shape[:-1] + plan._output_shape, plan._output_dtype)
            _core.execute(plan._handle, x, result)
            return result
    return NotImplemented


def _one(x, n, axis, norm, out, inverse, real, hermitian=False):
    size = None if n is None else (index(n),)
    if size and size[0] < 1:
        raise ValueError("n must be positive")
    axis = index(axis)
    if type(x) is np.ndarray and out is None and axis in (-1, x.ndim - 1):
        result = _last(
            x, None if size is None else size[0], norm, inverse, real, hermitian
        )
        if result is not NotImplemented:
            return result
    return _transform(x, size, (axis,), norm, out, inverse, real, hermitian)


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


def hfft(x, n=None, axis=-1, norm=None, *, out=None):
    """Transform a compact Hermitian signal into a real spectrum."""
    return _one(x, n, axis, norm, out, False, False, True)


def ihfft(x, n=None, axis=-1, norm=None, *, out=None):
    """Transform a real spectrum into a compact Hermitian signal."""
    return _one(x, n, axis, norm, out, True, False, True)


def hfftn(x, s=None, axes=None, norm=None, *, out=None):
    """Transform Hermitian data with a compact last axis into a real spectrum."""
    return _transform(x, s, axes, norm, out, False, False, True)


def ihfftn(x, s=None, axes=None, norm=None, *, out=None):
    """Recover Hermitian data from an N-dimensional real spectrum."""
    return _transform(x, s, axes, norm, out, True, False, True)


def hfft2(x, s=None, axes=(-2, -1), norm=None, *, out=None):
    """Compute a two-dimensional Hermitian forward FFT."""
    return hfftn(x, s, axes, norm, out=out)


def ihfft2(x, s=None, axes=(-2, -1), norm=None, *, out=None):
    """Compute a two-dimensional Hermitian inverse FFT."""
    return ihfftn(x, s, axes, norm, out=out)
