# SciPy FFT backend

Install from the repository root with `python -m pip install ".[scipy]"`. Use [scipy.fft.set_backend](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.set_backend.html) with the module object.

```python
import numpy as np
from scipy import fft, signal
from whatthefft import scipy_backend

x = np.random.default_rng(1).normal(size=48000).astype(np.float32)
kernel = np.hanning(1024).astype(np.float32)
with fft.set_backend(scipy_backend, only=True):
    y = signal.fftconvolve(x, kernel, mode="same")
    frequencies, density = signal.welch(y, fs=48000, nperseg=1024)
```

The backend handles `fft`, `ifft`, `rfft`, `irfft` and their `2` and `n` variants for NumPy data. It preserves the input even when `overwrite_x=True`. Use one worker. Unsupported operations return `NotImplemented` to SciPy, which can try its next backend unless `only=True`. Remove the context to restore the caller's default.

Run `python -m pytest -q tests/test_python.py` to exercise strict dispatch and signal workloads. Performance depends on padding, data layout, plan reuse and the number of calls through Python.
