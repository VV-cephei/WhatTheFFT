# PyTorch eager CPU adapter

Install PyTorch and WhatTheFFT in the same Python environment. With the [torch.fft API](https://docs.pytorch.org/docs/2.16/fft.html), scope the adapter around the code you want to evaluate.

```python
import torch
from whatthefft.torch_backend import WhatTheFFT

x = torch.randn(16, 1024, requires_grad=True)
with WhatTheFFT(strict=True) as mode:
    spectrum = torch.fft.rfft(x)
    y = torch.fft.irfft(spectrum * 0.5, n=x.size(-1))
    y.square().mean().backward()
assert mode.calls == 2
torch.testing.assert_close(y, x * 0.5)
```

The context handles the 18 complex, real and Hermitian FFT functions in 1D, 2D and ND. It supports ordinary strided CPU tensors, float32, float64, complex64, complex128 and reverse-mode gradients. No tensor data leaves the CPU. A contiguous input can share storage with its NumPy view. Padding, strided input or type conversions can allocate.

CPU integer and boolean FFT inputs promote to PyTorch’s default floating type when that is float32 or float64. A matching real or complex `out=` destination may use a different precision or a strided view. An empty destination can be resized. Output copies preserve PyTorch’s version counter. Operations with `out=` and active gradients, half precision, GPU devices and unsupported layouts use the host by default. Strict mode raises on unsupported calls to intercepted functions.

## Short-time Fourier transforms

The same scope covers `torch.stft`, `torch.istft` and their tensor methods on a signal or batch of signals. The adapter uses PyTorch operations for padding, windowing and overlap-add, and WhatTheFFT for the frame transforms. Supply `return_complex=True` for analysis. Pass `length` to synthesis when you need the exact original length.

```python
import torch
from whatthefft.torch_backend import WhatTheFFT

x = torch.randn(2, 16000)
options = dict(n_fft=525, win_length=400, hop_length=160, window=torch.hann_window(400))
with WhatTheFFT(strict=True) as mode:
    frames = torch.stft(x, return_complex=True, **options)
    y = torch.istft(frames, length=x.size(-1), **options)
assert mode.calls == 2
torch.testing.assert_close(y, x, atol=2e-5, rtol=2e-5)
```

Both directions support normalization, odd lengths and full spectra. Complex input or a complex window needs a full spectrum. Inverse complex output needs `return_complex=True`. For `align_to_window=True`, a final frame that needs an extra sample of right padding is left to the installed PyTorch version. A zero window overlap envelope on the returned interval raises an error.

Use eager mode. Graph capture, forward-mode differentiation, custom tensor subclasses, torch.func transforms and distributed tensors are outside the tested scope.

The backward pass uses the opposite exponent and dual normalization. In a compact real spectrum, interior bins have mirrored partners. The forward adjoint halves their weights before the inverse, and the inverse adjoint doubles them after the forward. DC and the even Nyquist bin are unchanged.

For eligible contiguous CPU inputs with no gradient tracking, the adapter borrows the tensor through DLPack and returns a new tensor with its own storage. The output survives cache eviction or a closed mode. As with other externally allocated storage, clone it first if you need a resizable allocation. Plans support at most 2²⁰ points on this path. The general adapter handles axis changes, padding, views, gradients and larger shapes. Real inverse STFT with a matching real window can combine windowing, overlap-add and normalization in one native call.

Run `python -m pytest -q tests/test_torch.py tests/test_torch_signal.py tests/test_tensor.py`. The tests compare against PyTorch values and derivatives, including independent finite-difference gradient checks. Keep the context narrow to minimize dispatch overhead for unrelated tensor operations.
