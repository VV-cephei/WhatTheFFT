import pytest

torch = pytest.importorskip("torch")
from whatthefft.torch_backend import WhatTheFFT  # noqa: E402


@pytest.mark.parametrize(
    "name",
    [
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
    ],
)
@pytest.mark.parametrize("norm", [None, "ortho", "forward"])
@pytest.mark.parametrize("single", [False, True])
def test_forward_and_adjoint(name, norm, single):
    real = name.startswith(("r", "ih"))
    dtype = (
        (torch.float32 if single else torch.float64)
        if real
        else (torch.complex64 if single else torch.complex128)
    )
    gen = torch.Generator().manual_seed(37)
    x = torch.randn((3, 4, 8), dtype=dtype, generator=gen, requires_grad=True)
    view = x.transpose(0, 2).conj()
    if name.endswith(("2", "n")):
        cases = [
            {},
            {"s": (11, 6), "dim": (0, 2)},
            {"s": (2, 5), "dim": (1, 0)},
            {"s": (5, -1), "dim": (0, 2)},
        ]
    else:
        cases = [{}, {"n": 4, "dim": 1}, {"n": 7, "dim": 0}]
    fn = getattr(torch.fft, name)
    for kwargs in cases:
        ref = fn(view, norm=norm, **kwargs)
        with WhatTheFFT(strict=True) as mode:
            result = fn(view, norm=norm, **kwargs)
            assert mode.calls == 1
        tol = 2e-5 if single else 1e-11
        torch.testing.assert_close(result, ref, rtol=tol, atol=tol)
        weight = torch.randn(result.shape, dtype=result.dtype, generator=gen)
        got = torch.autograd.grad(result, x, weight, retain_graph=True)[0]
        expected = torch.autograd.grad(ref, x, weight, retain_graph=True)[0]
        torch.testing.assert_close(got, expected, rtol=tol, atol=tol)


def test_training_and_scope():
    x = torch.randn(3, 9, dtype=torch.float64, requires_grad=True)
    h = torch.randn(5, dtype=torch.complex128, requires_grad=True)
    original = torch.fft.rfft

    def loss():
        return torch.fft.irfft(torch.fft.rfft(x) * h, n=9).square().sum()

    expected = torch.autograd.grad(loss(), (x, h))
    with WhatTheFFT(strict=True) as mode:
        actual = torch.autograd.grad(loss(), (x, h))
        assert mode.calls == 2
    assert torch.fft.rfft is original
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b)


def test_gradcheck():
    x = torch.randn(2, 5, dtype=torch.float64, requires_grad=True)
    z = torch.randn(2, 3, dtype=torch.complex128, requires_grad=True)
    with WhatTheFFT(strict=True):
        assert torch.autograd.gradcheck(torch.fft.rfft, (x,))
        assert torch.autograd.gradcheck(lambda v: torch.fft.irfft(v, n=5), (z,))
        assert torch.autograd.gradgradcheck(torch.fft.rfft, (x,))


def test_fallback_and_real_promotion():
    x = torch.arange(32, dtype=torch.float32)
    expected = torch.fft.fft(x)
    out = torch.empty_like(expected)
    with WhatTheFFT() as mode:
        torch.testing.assert_close(torch.fft.fft(input=x), expected)
        assert mode.calls == 1
        assert torch.fft.fft(x, out=out) is out
        assert mode.calls == 1
    torch.testing.assert_close(out, expected)
    with WhatTheFFT(strict=True):
        with pytest.raises(NotImplementedError):
            torch.fft.fft(x, out=out)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n", [45, 96, 315, 324, 978])
def test_overlapping_frame_adjoint(n, dtype):
    gen = torch.Generator().manual_seed(n)
    x = torch.randn(10 * n, dtype=dtype, generator=gen, requires_grad=True)
    frames = x.unfold(0, n, n // 2)
    expected = torch.fft.rfft(frames, norm="ortho")
    with WhatTheFFT(strict=True) as mode:
        y = torch.fft.rfft(frames, norm="ortho")
        assert mode.calls == 1
    tol = 2e-5 if dtype == torch.float32 else 1e-11
    torch.testing.assert_close(y, expected, rtol=tol, atol=tol)
    w = torch.randn(y.shape, dtype=y.dtype, generator=gen)
    want = torch.autograd.grad(expected, x, w, retain_graph=True)[0]
    got = torch.autograd.grad(y, x, w)[0]
    torch.testing.assert_close(got, want, rtol=tol, atol=tol)


def test_hermitian_adjoint():
    z = torch.randn(2, 4, dtype=torch.complex128, requires_grad=True)
    x = torch.randn(2, 7, dtype=torch.float64, requires_grad=True)
    with WhatTheFFT(strict=True):
        assert torch.autograd.gradcheck(lambda a: torch.fft.hfft(a, n=7), (z,))
        assert torch.autograd.gradcheck(torch.fft.ihfft, (x,))
        assert torch.autograd.gradgradcheck(torch.fft.ihfft, (x,))
