"""Eager CPU short-time Fourier transforms with differentiable framing."""

from operator import index
import warnings

import numpy as np
import torch
import torch.nn.functional as F

from . import _core


def _audio(x):
    return (
        type(x) in (torch.Tensor, torch.nn.Parameter)
        and x.device.type == "cpu"
        and x.layout == torch.strided
        and x.dtype in (torch.float32, torch.float64, torch.complex64, torch.complex128)
        and not x.is_nested
    )


def _window(x, n, hop_length, win_length, window):
    hop = n // 4 if hop_length is None else index(hop_length)
    size = n if win_length is None else index(win_length)
    if hop <= 0 or not 1 <= size <= n <= 2**24:
        return None
    if window is None:
        warnings.warn(
            "No window supplied. Applying a rectangular window.",
            UserWarning,
            stacklevel=4,
        )
        if size < n:
            window = x.real.new_ones(size)
    elif not _audio(window) or window.shape != (size,):
        return None
    left = (n - size) // 2
    right = n - size - left
    if size < n:
        window = F.pad(window, (left, right))
    return hop, window, left, right


def stft(
    transform,
    input,
    n_fft,
    hop_length=None,
    win_length=None,
    window=None,
    center=True,
    pad_mode="reflect",
    normalized=False,
    onesided=None,
    return_complex=None,
    align_to_window=None,
):
    if not _audio(input) or input.ndim not in (1, 2) or not input.numel():
        return NotImplemented
    if center and (
        align_to_window is not None
        or pad_mode not in ("reflect", "replicate", "circular", "constant")
    ):
        return NotImplemented
    n = index(n_fft)
    config = _window(input, n, hop_length, win_length, window)
    if config is None:
        return NotImplemented
    hop, window, left, right = config
    complex_input = input.is_complex() or (window is not None and window.is_complex())
    if onesided is None:
        onesided = not complex_input
    if (onesided and complex_input) or (return_complex is None and not complex_input):
        return NotImplemented
    x = input.unsqueeze(0) if input.ndim == 1 else input
    if center:
        if pad_mode == "reflect" and n // 2 >= x.size(-1):
            return NotImplemented
        x = F.pad(x, (n // 2, n // 2), mode=pad_mode)
    elif align_to_window:
        # Some PyTorch versions pad equally on both sides in this mode.
        # Leave a final frame needing one extra right sample to the host.
        width = n - left - right
        if left != right and (x.size(-1) - width) % hop == 0:
            return NotImplemented
        x = F.pad(x, (left, right))
    if n > x.size(-1):
        return NotImplemented
    frames = x.unfold(-1, n, hop)
    if window is not None:
        frames = frames * window
    norm = "ortho" if normalized else "backward"
    if input.ndim == 1:
        frames = frames.squeeze(0)
    y = transform("fft" if complex_input else "rfft", frames, norm=norm)
    if y is NotImplemented:
        return NotImplemented
    if not onesided and not complex_input:
        y = torch.cat((y, y[..., 1 : (n + 1) // 2].flip(-1).conj()), dim=-1)
    y = y.transpose(-2, -1)
    if return_complex is False:
        warnings.warn(
            "return_complex=False is deprecated. Use torch.view_as_real on the complex result.",
            UserWarning,
            stacklevel=3,
        )
        return torch.view_as_real(y)
    return y


def _overlap(frames, hop, size):
    n = frames.size(-1)
    return F.fold(
        frames.transpose(-2, -1), (1, size), kernel_size=(1, n), stride=(1, hop)
    ).flatten(-3)


def istft(
    transform,
    input,
    n_fft,
    hop_length=None,
    win_length=None,
    window=None,
    center=True,
    normalized=False,
    onesided=None,
    length=None,
    return_complex=False,
):
    if (
        not _audio(input)
        or not input.is_complex()
        or input.ndim not in (2, 3)
        or not input.numel()
    ):
        return NotImplemented
    n = index(n_fft)
    config = _window(input, n, hop_length, win_length, window)
    if config is None:
        return NotImplemented
    hop, window, left, right = config
    if length is not None:
        length = index(length)
        if length <= 0:
            return NotImplemented
    if hop > n - left - right or (
        not return_complex and window is not None and window.is_complex()
    ):
        return NotImplemented
    bins, count = input.shape[-2:]
    if onesided is None:
        onesided = bins != n
    if (return_complex and onesided) or bins != (n // 2 + 1 if onesided else n):
        return NotImplemented
    size = n + hop * (count - 1)
    start = n // 2 if center else 0
    end = size - start if length is None else min(size, start + length)
    if end <= start:
        return NotImplemented
    spectrum = input.transpose(-1, -2)
    if not return_complex:
        spectrum = spectrum[..., : n // 2 + 1]
    frames = transform(
        "ifft" if return_complex else "irfft",
        spectrum,
        n=n,
        norm="ortho" if normalized else "backward",
    )
    if frames is NotImplemented:
        return NotImplemented
    if window is None:
        window = frames.real.new_ones(n)
    if (
        not frames.is_complex()
        and frames.dtype == window.dtype
        and frames.is_contiguous()
        and window.is_contiguous()
        and not frames.requires_grad
        and not window.requires_grad
    ):
        raw = frames.numpy()
        samples = np.empty((*raw.shape[:-2], end - start), dtype=raw.dtype)
        _core.overlap(raw, window.resolve_neg().numpy(), samples, hop, start)
        result = torch.from_numpy(samples)
    else:
        frames = frames * window
        samples = _overlap(frames, hop, size)[..., start:end]
        # PyTorch squares the synthesis window even for a complex window.
        # Trim any padded ends before checking the overlap condition.
        envelope = _overlap(window.square().expand(count, n), hop, size)[start:end]
        if envelope.abs().min().item() < 1e-11:
            raise RuntimeError("window overlap add condition failed")
        result = samples / envelope
    if length is not None and result.size(-1) < length:
        warnings.warn(
            "Requested length exceeds the signal. Padding the tail with zeros.",
            UserWarning,
            stacklevel=3,
        )
        result = F.pad(result, (0, length - result.size(-1)))
    return result
