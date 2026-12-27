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

The context handles the twelve complex and real FFT functions in 1D, 2D and ND. It supports ordinary strided CPU tensors, float32, float64, complex64, complex128 and reverse-mode gradients. No tensor data leaves the CPU. A contiguous input can share storage with its NumPy view. Padding, strided input or type conversions can allocate.

By default, unsupported arguments such as `out=`, half precision and GPU devices fall back to the original operation. Strict mode raises on unsupported calls to the twelve intercepted functions. Other operations, including `torch.stft` internals, are outside this adapter. Use eager mode. Graph capture, forward-mode differentiation, custom tensor subclasses, torch.func transforms and distributed tensors are outside the tested scope.

The backward pass uses the opposite exponent and dual normalization. In a compact real spectrum, interior bins have mirrored partners. The forward adjoint halves their weights before the inverse, and the inverse adjoint doubles them after the forward. DC and the even Nyquist bin are unchanged.

Run `python -m pytest -q tests/test_torch.py`. The tests compare against PyTorch values and derivatives, including independent finite-difference gradient checks. Keep the context narrow to minimize dispatch overhead for unrelated tensor operations.
