"""Strict eager dispatch and adjoints for audio frames and FFT destinations."""

import inspect
import warnings

import pytest

torch = pytest.importorskip("torch")
from whatthefft.torch_backend import WhatTheFFT  # noqa: E402


def check(out, ref):
    tol = 3e-5 if out.dtype in (torch.float32, torch.complex64) else 4e-12
    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128]
)
@pytest.mark.parametrize(
    "n,win,hop",
    [
        (15, 13, 4),
        (16, 16, 5),
        (45, 36, 11),
        (97, 73, 19),
        (128, 100, 25),
        (525, 400, 160),
    ],
)
@pytest.mark.parametrize("normalized", [True, False])
def test_frames(dtype, n, win, hop, normalized):
    gen = torch.Generator().manual_seed(591)
    x = torch.randn(2, 2 * (7 * n + 1), dtype=dtype, generator=gen)[:, ::2]
    w = torch.hann_window(win, dtype=x.real.dtype)
    options = dict(
        n_fft=n, hop_length=hop, win_length=win, window=w, normalized=normalized
    )
    for onesided in [None, False] if not x.is_complex() else [False]:
        options["onesided"] = onesided
        for a in [x, x[0]]:
            z = torch.stft(a, **options, return_complex=True)
            inverse = dict(**options, length=a.size(-1), return_complex=a.is_complex())
            y = torch.istft(z, **inverse)
            with WhatTheFFT(strict=True) as mode:
                result = torch.stft(a, **options, return_complex=True)
                recovered = torch.istft(result, **inverse)
                assert mode.calls == 2
            check(result, z)
            check(recovered, y)
            check(recovered, a)


@pytest.mark.parametrize(
    "complex_signal,complex_window",
    [(False, False), (True, False), (True, True), (False, True)],
)
@pytest.mark.parametrize("center", [True, False])
@pytest.mark.parametrize("normalized", [True, False])
def test_audio_gradients(complex_signal, complex_window, center, normalized):
    gen = torch.Generator().manual_seed(213)

    def rand(shape, cplx):
        return torch.randn(
            shape,
            dtype=torch.complex128 if cplx else torch.float64,
            generator=gen,
            requires_grad=True,
        )

    x = rand((2, 56), complex_signal)
    w = 1 + 0.1 * rand((9,), complex_window)
    options = dict(
        n_fft=9,
        hop_length=3,
        window=w,
        center=center,
        normalized=normalized,
        onesided=not (complex_signal or complex_window),
    )
    ref = x.stft(**options, return_complex=True)
    weight = rand(ref.shape, True).detach()
    grads = torch.autograd.grad(ref, (x, w), weight)
    with WhatTheFFT(strict=True) as mode:
        got = x.stft(**options, return_complex=True)
        deriv = torch.autograd.grad(got, (x, w), weight)
        assert mode.calls == 1
    check(got, ref)
    for a, b in zip(deriv, grads):
        check(a, b)
    z = rand(ref.shape, True)
    inverse = dict(**options, return_complex=complex_window or complex_signal)
    ref = z.istft(**inverse)
    weight = rand(ref.shape, ref.is_complex()).detach()
    grads = torch.autograd.grad(ref, (z, w), weight)
    with WhatTheFFT(strict=True) as mode:
        got = z.istft(**inverse)
        deriv = torch.autograd.grad(got, (z, w), weight)
        assert mode.calls == 1
    check(got, ref)
    for a, b in zip(deriv, grads):
        check(a, b)


@pytest.mark.parametrize("pad_mode", ["reflect", "constant", "circular", "replicate"])
def test_modes(pad_mode):
    x = torch.randn(320)
    options = dict(
        n_fft=47,
        hop_length=15,
        window=torch.hann_window(47, dtype=torch.float64),
        pad_mode=pad_mode,
    )
    reference = torch.stft(x, **options, return_complex=True)
    with WhatTheFFT(strict=True):
        check(torch.stft(x, **options, return_complex=True), reference)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            check(
                torch.stft(x, **options, return_complex=False),
                torch.view_as_real(reference),
            )


@pytest.mark.skipif(
    "align_to_window" not in inspect.signature(torch.stft).parameters,
    reason="requires align_to_window",
)
@pytest.mark.parametrize("win", [8, 9, 10, 15])
def test_aligned_window(win):
    x = torch.randn(80, dtype=torch.float64)
    options = dict(
        n_fft=16,
        hop_length=4,
        win_length=win,
        window=torch.hann_window(win, dtype=x.dtype),
        center=False,
        align_to_window=True,
        return_complex=True,
    )
    ref = torch.stft(x, **options)
    with WhatTheFFT(strict=True):
        check(torch.stft(x, **options), ref)


def test_overlap_errors_and_lengths():
    x = torch.randn(3, 150)
    w = torch.hann_window(23)
    with WhatTheFFT(strict=True):
        z = torch.stft(x, 23, hop_length=5, window=w, return_complex=True)
        with pytest.raises(RuntimeError, match="window overlap add"):
            torch.istft(z, 23, hop_length=5, window=w, center=False)
        with pytest.raises(NotImplementedError):
            torch.istft(z, 23, hop_length=5, window=w, return_complex=True)
    full = torch.randn(2, 23, 19, dtype=torch.complex128)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for length in [None, 20, 120]:
            options = dict(n_fft=23, hop_length=5, length=length, onesided=False)
            ref = torch.istft(full, **options)
            with WhatTheFFT(strict=True):
                check(torch.istft(full, **options), ref)
        ref = torch.stft(x, 17, win_length=11, return_complex=True)
        with WhatTheFFT(strict=True):
            check(torch.stft(x, 17, win_length=11, return_complex=True), ref)


@pytest.mark.parametrize(
    "name",
    [
        "fft",
        "ifft",
        "rfft",
        "irfft",
        "hfft",
        "ihfft",
        "fftn",
        "ifftn",
        "rfft2",
        "irfft2",
        "hfft2",
        "ihfft2",
    ],
)
def test_destinations_and_integer_inputs(name):
    op = getattr(torch.fft, name)
    x = torch.arange(60, dtype=torch.int32).reshape(3, 4, 5)
    ref = op(x)
    dtype = torch.complex128 if ref.is_complex() else torch.float64
    out = torch.empty(*ref.shape, 2, dtype=dtype)[..., 0]
    empty = torch.empty(0, dtype=ref.dtype)
    version = out._version
    with WhatTheFFT(strict=True) as mode:
        assert op(x, out=out) is out
        assert op(x, out=empty) is empty
        assert mode.calls == 2
    assert out._version > version
    check(out.to(ref.dtype), ref)
    check(empty, ref)


def test_fft_out_autograd_fallback():
    x = torch.randn(2, 11, requires_grad=True)
    out = torch.empty(2, 11, dtype=torch.complex64)
    with WhatTheFFT() as mode:
        with pytest.raises(RuntimeError):
            torch.fft.fft(x, out=out)
        assert mode.calls == 0
    with WhatTheFFT(strict=True), torch.no_grad():
        assert torch.fft.fft(x, out=out) is out
    check(out, torch.fft.fft(x))


@pytest.mark.skipif(
    "align_to_window" not in inspect.signature(torch.stft).parameters,
    reason="requires align_to_window",
)
def test_asymmetric_alignment_delegates():
    x = torch.randn(79)

    def aligned():
        return torch.stft(
            x,
            16,
            4,
            15,
            torch.hann_window(15),
            center=False,
            align_to_window=True,
            return_complex=True,
        )

    with WhatTheFFT(strict=True):
        with pytest.raises(NotImplementedError):
            aligned()
    # Older hosts reject the final frame. Newer implementations may pad it.
    try:
        ref = aligned()
    except RuntimeError:
        with WhatTheFFT() as mode, pytest.raises(RuntimeError):
            aligned()
    else:
        with WhatTheFFT() as mode:
            check(aligned(), ref)
    assert mode.calls == 0
