# WhatTheFFT

**Fourier transforms for C, C++ and Python.** One CPU thread per plan, reusable workspace, and no FFT library dependencies. Released under [0BSD](LICENSE).

WhatTheFFT computes real and complex FFTs in single or double precision. It supports batches, multiple dimensions, powers of two, mixed radices and prime lengths. On x86-64 with AVX2 and FMA, optimized kernels cover powers of two and many lengths built from factors 2, 3, 5, 7, 11 and 13. Other sizes and CPUs have a portable C++17 path.

[Try one of ten host integrations](integrations) · [CPU benchmark results](benchmarks/results/3700x-v2/SCORECARD.md) · [API and memory layout](docs/api.md)

## Try it with Python

From a checkout, with a C++17 compiler, Python development headers and Python 3.9 or newer installed, run

```sh
python -m pip install ".[scipy]"
```

```python
import numpy as np
import whatthefft as fft

x = np.random.default_rng(7).normal(size=(8, 1024))
bins = fft.rfft(x)
np.testing.assert_allclose(fft.irfft(bins), x, atol=1e-12)

# Reuse a plan and an output array for a stream of frames.
with fft.Plan(1024, real=True) as forward:
    forward(x, out=bins)
    print(forward.backend)
```

The functions `fft`, `ifft`, `rfft` and `irfft` accept a length and axis. Their `2` and `n` variants accept a shape and axes. Single-precision inputs stay single precision. For odd lengths, pass the original length to `irfft` or the original shape to `irfftn`.

### Use it in SciPy

```python
from scipy import fft as scipy_fft, signal
from whatthefft import scipy_backend

with scipy_fft.set_backend(scipy_backend, only=True):
    filtered = signal.fftconvolve([1., 2., 3.], [0.5, 0.5])
```

The [SciPy context manager](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.set_backend.html) scopes the change. Use `only=True` to detect unsupported calls during testing. Omit it to allow fallback for routines such as DCT, multi-worker requests, external plans and extended precision.

### Use it in PyTorch

```python
import torch
from whatthefft.torch_backend import WhatTheFFT

with WhatTheFFT(strict=True):
    spectrum = torch.fft.rfft(torch.randn(32, 1024))
```

The [PyTorch adapter](integrations/pytorch) supports eager CPU transforms and reverse-mode gradients. The [SciPy integration guide](integrations/scipy) includes a signal-processing example.

## Build the native library

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DWTFFT_TESTS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
cmake --install build --prefix "$PWD/build/install"
```

Add `-DBUILD_SHARED_LIBS=ON` to build a shared library. Use `find_package(whatthefft CONFIG REQUIRED)` or `add_subdirectory(WhatTheFFT)`, then link `whatthefft::whatthefft`.

```cpp
#include <whatthefft.hpp>
#include <complex>
#include <vector>

int main() {
    std::vector<float> samples(1024);
    std::vector<std::complex<float>> bins(513);
    whatthefft::Plan<float> forward(1024, WTFFT_FORWARD, 1, WTFFT_R2C);
    forward.execute(samples.data(), bins.data());
}
```

The [C API](include/whatthefft.h) includes batched and in-place transforms. The [C++ wrapper](include/whatthefft.hpp) owns the same plans. For streaming input, [pass a byte stride](docs/api.md#overlapping-input-frames-and-padded-output) to process overlapping frames or write padded output without packing rows yourself. See [the transform contract](docs/api.md) for normalization, dimensions, memory and concurrency.

## Integration status

| Use case | Opt-in integration |
|---|---|
| Scoped Python calls | [SciPy](integrations/scipy), [PyTorch](integrations/pytorch) |
| External plugin or caller header | [OpenCV](integrations/opencv), [FLINT approximate complex DFT](integrations/flint) |
| Local build with a small, reversible patch | [FFmpeg](integrations/ffmpeg), [GNU Radio](integrations/gnuradio), [LAMMPS](integrations/lammps), [JUCE](integrations/juce), [Audacity](integrations/audacity), [Blender Ocean](integrations/blender) |

All ten adapters are experimental. Each [integration guide](integrations) describes coverage, limitations and rollback. Installing this library leaves the original applications unchanged.

## Performance

On a Ryzen 7 3700X, [the second measured revision](benchmarks/results/3700x-v2) took less time in **602 of 608 host comparisons**. Of those 608 cases, 587 improved by more than 5%, 19 were within 5%, and two regressed by more than 5%. These results cover specific CPU operations, including a single-worker ocean harness and an approximate FLINT DFT. Whole-application speedups depend on how much time the application spends in those operations.

The standalone comparison used one CPU thread, reused plans, and measured forward execution across 516 cases. Each case received equal weight.

| Reference | Cases won | Time saved by geometric mean |
|---|---:|---:|
| FFTW MEASURE | 487/516 | 40.8% |
| Intel oneMKL sequential | 510/516 | 52.8% |
| PocketFFT with plan cache | 498/516 | 61.2% |
| Fastest of the three per case | 467/516 | 28.0% |

[![Comparison with the first build on identical workloads](benchmarks/results/3700x-v2/comparison.png)](benchmarks/results/3700x-v2/CHANGES.md)

The [replay](benchmarks/results/3700x-v2/CHANGES.md) includes sizes used during development. See [all slow cases](benchmarks/results/3700x-v2/CHANGES.md#remaining-standalone-losses) and [how to reproduce the measurements](benchmarks). Benchmark your own CPU, sizes and batch layout before enabling a backend.

See [contributing and testing](CONTRIBUTING.md). The [license](LICENSE) allows redistribution and commercial use without an attribution condition. External programs and optional dependencies retain their own licenses.
