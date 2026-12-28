"""Opt in to WhatTheFFT for supported eager torch.fft calls on CPU.

    with WhatTheFFT(strict=True):
        y = torch.fft.rfft(x)

No global replacement of torch functions. Calls on unsupported devices
use the original PyTorch implementation unless strict mode is enabled.
"""

from math import prod
from operator import index

import numpy as np
import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode
from torch.utils.dlpack import to_dlpack, from_dlpack

import whatthefft as _fft
from . import _torch_signal

__all__ = ["WhatTheFFT"]

_NAMES = {
    getattr(torch.fft, name): name
    for name in _fft._FOURIER_NAMES
    if hasattr(torch.fft, name)
}
_AUDIO = {
    torch.stft: _torch_signal.stft,
    torch.Tensor.stft: _torch_signal.stft,
    torch.istft: _torch_signal.istft,
    torch.Tensor.istft: _torch_signal.istft,
}
_INTS = {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64, torch.bool}
_TYPES = {torch.float32, torch.float64, torch.complex64, torch.complex128}
_DUAL = {
    None: "forward",
    "backward": "forward",
    "ortho": "ortho",
    "forward": "backward",
}


def _compute(x, shape, inverse, real, norm, hermitian):
    dtype = np.float32 if x.dtype in (torch.float32, torch.complex64) else np.float64
    factory = _fft._cached if prod(shape) <= 2**20 else _fft.Plan
    plan = factory(
        shape, dtype=dtype, inverse=inverse, real=real, hermitian=hermitian, norm=norm
    )
    values = x.detach().resolve_conj().resolve_neg().numpy()
    return torch.from_numpy(plan(values))


def _weight(x, n, factor):
    # DC and even-length Nyquist have no separate conjugate partner.
    z = x.clone()
    z[..., 1 : (n + 1) // 2] *= factor
    return z


class _Transform(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, shape, inverse, real, norm, hermitian):
        ctx.spec = (shape, inverse, real, norm, hermitian)
        return _compute(x, shape, inverse, real, norm, hermitian)

    @staticmethod
    def backward(ctx, grad):
        shape, inverse, real, norm, hermitian = ctx.spec
        if (real and not inverse) or (hermitian and inverse):
            grad = _weight(grad, shape[-1], 0.5)
        grad = _Transform.apply(grad, shape, not inverse, real, _DUAL[norm], hermitian)
        if (real and inverse) or (hermitian and not inverse):
            grad = _weight(grad, shape[-1], 2)
        return grad, None, None, None, None, None


def _inference(x, name, sizes, dim, norm):
    # Tensor.numpy checks device, native dtype, layout and view bits.
    # Never detach a training tensor. Fall back for unsupported views.
    if (
        type(x) is not torch.Tensor
        or x.requires_grad
        or norm not in _DUAL
        or not x.is_cpu
        or x.is_nested
    ):
        return NotImplemented
    try:
        a = x.numpy()
    except (TypeError, RuntimeError):
        return NotImplemented
    result = _fft._trailing(a, name, sizes, dim, norm)
    if result is NotImplemented:
        return NotImplemented
    return torch.from_numpy(result)


def _nd(name, input, s=None, dim=None, norm=None, *, out=None):
    x = input
    if out is None:
        sizes = None if s is None else _fft._tuple(s)
        dims = None if dim is None else _fft._tuple(dim)
        result = _inference(x, name, sizes, dims, norm)
        if result is not NotImplemented:
            return result
    if (
        type(x) not in (torch.Tensor, torch.nn.Parameter)
        or x.device.type != "cpu"
        or x.layout != torch.strided
        or norm not in _DUAL
        or x.is_nested
        or x.is_conj()
        and x.is_inference()
    ):
        return NotImplemented
    if x.dtype in _INTS:
        x = x.to(torch.get_default_dtype())
    if x.dtype not in _TYPES:
        return NotImplemented
    if out is not None and (
        type(out) is not torch.Tensor
        or out.device.type != "cpu"
        or out.layout != torch.strided
        or out.is_nested
        or out.dtype not in _TYPES
        or (torch.is_grad_enabled() and (x.requires_grad or out.requires_grad))
    ):
        return NotImplemented
    inverse = name.startswith("i")
    real = "rfft" in name
    hermitian = "hfft" in name
    real_in = (real and not inverse) or (hermitian and inverse)
    if real_in and x.is_complex():
        return NotImplemented
    sizes = None if s is None else _fft._tuple(s)
    if dim is None:
        count = x.ndim if sizes is None else len(sizes)
        dims = tuple(range(x.ndim - count, x.ndim))
    else:
        dims = _fft._tuple(dim)
    if (
        not dims
        or len(dims) > x.ndim
        or any(d < -x.ndim or d >= x.ndim for d in dims)
        or (sizes is not None and len(sizes) != len(dims))
    ):
        return NotImplemented
    dims = tuple(d % x.ndim for d in dims)
    if len(set(dims)) != len(dims):
        return NotImplemented
    trailing = tuple(range(x.ndim - len(dims), x.ndim))
    if dims != trailing:
        x = x.movedim(dims, trailing)
    lengths = list(x.shape[-len(dims) :])
    if (real and inverse) or (hermitian and not inverse):
        lengths[-1] = 2 * (lengths[-1] - 1)
    if sizes is not None:
        lengths = [n if n != -1 else old for n, old in zip(sizes, lengths)]
    shape = tuple(lengths)
    try:
        _fft._validate(shape)
    except ValueError:
        return NotImplemented
    if (real and inverse) or (hermitian and not inverse):
        lengths[-1] = lengths[-1] // 2 + 1
    # Use PyTorch operations for layout changes so autograd also handles
    # cropped, padded, strided, real and conjugate views correctly.
    if tuple(lengths) != x.shape[-len(lengths) :]:
        pad = []
        for axis, n in enumerate(reversed(lengths), 1):
            pad.extend((0, n - x.size(-axis)))
        x = F.pad(x, pad)
    if not real_in and not x.is_complex():
        x = x.to(torch.complex64 if x.dtype == torch.float32 else torch.complex128)
    if torch.is_grad_enabled() and x.requires_grad:
        y = _Transform.apply(x, shape, inverse, real, norm, hermitian)
    else:
        y = _compute(x, shape, inverse, real, norm, hermitian)
    if dims != trailing:
        y = y.movedim(trailing, dims)
    if out is None:
        return y
    if out.is_complex() != y.is_complex():
        return NotImplemented
    if out.shape != y.shape:
        if out.numel() != 0:
            return NotImplemented
        out.resize_(y.shape)
    # copy_ preserves the tensor version counter and handles views and
    # precision conversions. All input was read before writing to out.
    return out.copy_(y)


def _one(name, input, n=None, dim=-1, norm=None, *, out=None):
    if n is not None and index(n) < 1:
        return NotImplemented
    s = None if n is None else (index(n),)
    return _nd(name, input, s, (index(dim),), norm, out=out)


class WhatTheFFT(TorchFunctionMode):
    """Scope eager CPU FFT dispatch to a with block.

    Set strict=True to reject unsupported arguments for the wrapped FFT
    operations. The calls counter records successful dispatches.
    """

    def __init__(self, *, strict=False):
        super().__init__()
        self.strict = strict
        self.calls = 0
        self._pool = _fft._tensor_pool()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        name = _NAMES.get(func)
        if name is not None:
            x = args[0] if args else (kwargs or {}).get("input")
            if (
                type(x) is torch.Tensor
                and not x.requires_grad
                and x.is_cpu
                and x.dtype in _TYPES
                and x.layout == torch.strided
                and not x.is_nested
                and not x.is_conj()
                and not x.is_neg()
            ):
                output = _fft._core.execute_tensor(
                    self._pool, to_dlpack(x), name, args, kwargs
                )
                if output is not NotImplemented:
                    self.calls += 1
                    return from_dlpack(output)
        kwargs = {} if kwargs is None else kwargs
        audio = _AUDIO.get(func)
        if audio is not None:
            value = audio(_one, *args, **kwargs)
            if value is not NotImplemented:
                self.calls += 1
                return value
            if self.strict:
                raise NotImplementedError(f"unsupported torch.{audio.__name__} call")
        if name is not None:
            if name.endswith(("2", "n")):
                if name.endswith("2") and len(args) < 3 and "dim" not in kwargs:
                    kwargs = dict(kwargs, dim=(-2, -1))
                value = _nd(name, *args, **kwargs)
            else:
                value = _one(name, *args, **kwargs)
            if value is not NotImplemented:
                self.calls += 1
                return value
            if self.strict:
                raise NotImplementedError(f"unsupported torch.fft.{name} call")
        return func(*args, **kwargs)
