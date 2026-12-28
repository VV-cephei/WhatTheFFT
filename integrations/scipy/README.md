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

The backend handles `fft`, `ifft`, `rfft`, `irfft`, `hfft`, `ihfft` and their `2` and `n` variants for NumPy data. It preserves the input even when `overwrite_x=True`. Use one worker. Unsupported operations return `NotImplemented` to SciPy, which can try its next backend unless `only=True`. Remove the context to restore the caller's default.

The same scope accepts `dct`, `idct`, `dst`, `idst` and their `n` variants for types I–IV, plus `fht` and `ifht`. This covers the 28 transform names dispatched by SciPy 1.15.3. SciPy keeps control of frequency vectors, shifts, padding suggestions, worker settings and backend selection.

### Compatibility details

- For complex DCT and DST data the SciPy adapter follows the host’s default endpoint convention for the requested normalization. The direct WhatTheFFT API honors an explicit `orthogonalize` setting on both components.
- Through SciPy 1.11, the adapter weights the first DST-II/III coefficient to match the host. SciPy 1.12 and later and the direct API use the last coefficient.
- Through SciPy 1.14, the adapter drops the imaginary part of the highest positive Hankel multiplier even on an odd grid. SciPy 1.15 and later and the direct API retain both components on odd grids.

## Window length and FFT length

`scipy.signal` uses `nfft` for the length of the Fourier transform of each frame. For example, this pads a 400-sample Hann window to 525 points. Use the same `nfft` on synthesis so the odd length is unambiguous.

```python
import numpy as np
from scipy import fft, signal
from whatthefft import scipy_backend

x = np.random.default_rng(7).normal(size=48000)
options = dict(window="hann", nperseg=400, noverlap=240, nfft=525)
with fft.set_backend(scipy_backend, only=True):
    f, t, z = signal.stft(x, **options)
    _, y = signal.istft(z, **options)
np.testing.assert_allclose(y[:len(x)], x, atol=1e-12)
```

For a single FFT use `fft.fft(x, n=525)` and `fft.ifft(bins, n=525)`. For multiple dimensions use `fft.fftn(x, s=shape)` and `fft.ifftn(bins, s=shape)`. These operate on uniform grids. SciPy owns windowing, frame placement, overlap-add and signal-level scaling. The backend runs the transforms.

Run `python -m pytest -q tests/test_python.py tests/test_signal.py tests/test_r2r.py tests/test_hankel.py` to exercise strict dispatch and signal workloads. Performance depends on padding, data layout, plan reuse and the number of calls through Python.
