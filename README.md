# WhatTheFFT

**Fourier transforms for C, C++ and Python.** One CPU thread per plan, reusable workspace, and no FFT library dependencies. Released under [0BSD](LICENSE).

WhatTheFFT computes real and complex FFTs in single or double precision. It supports batches, multiple dimensions, powers of two, mixed radices and prime lengths. On x86-64 with AVX2 and FMA, optimized kernels cover powers of two and many lengths built from factors 2, 3, 5, 7, 11 and 13. The portable C++17 path can use 128-bit vectors on SSE2, Arm NEON and WebAssembly SIMD targets, with scalar fallbacks for other builds and sizes.

[Coverage by operation and host](docs/coverage.md) · [Ten host integrations](integrations) · [CPU benchmark results](benchmarks/results/3700x-v4/SCORECARD.md) · [API and memory layout](docs/api.md)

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

Choose a transform by the data you have. The 1D functions take `n` and `axis`. The 2D and N-dimensional functions take `s` and `axes`. Single-precision inputs stay single precision.

| Signal and spectrum | 1D | 2D | N-dimensional |
| --- | --- | --- | --- |
| Complex signal, complex spectrum | `fft` / `ifft` | `fft2` / `ifft2` | `fftn` / `ifftn` |
| Real signal, compact spectrum | `rfft` / `irfft` | `rfft2` / `irfft2` | `rfftn` / `irfftn` |
| Compact Hermitian signal, real spectrum | `hfft` / `ihfft` | `hfft2` / `ihfft2` | `hfftn` / `ihfftn` |

For odd lengths, pass the full length to `irfft` and `hfft`, or the full shape to their multidimensional variants. The [SciPy examples](integrations/scipy) also show how to set `nfft` on windowed transforms.

For real cosine and sine bases, use [DCT and DST types I–IV](docs/api.md#cosine-and-sine-transforms) and their inverses. The Python package also includes frequency and shift helpers, fast padding lengths and [logarithmic Hankel transforms](docs/api.md#logarithmic-hankel-transforms).

### Use it in SciPy

```python
from scipy import fft as scipy_fft, signal
from whatthefft import scipy_backend

with scipy_fft.set_backend(scipy_backend, only=True):
    filtered = signal.fftconvolve([1., 2., 3.], [0.5, 0.5])
```

The [SciPy context manager](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.set_backend.html) scopes the change. Use `only=True` to detect unsupported calls during testing. Omit it to allow fallback for multi-worker requests, external plans and extended precision.

### Use it in PyTorch

```python
import torch
from whatthefft.torch_backend import WhatTheFFT

with WhatTheFFT(strict=True):
    spectrum = torch.fft.rfft(torch.randn(32, 1024))
```

The [PyTorch adapter](integrations/pytorch) supports eager CPU transforms, `torch.stft`, `torch.istft` and reverse-mode gradients. The [SciPy integration guide](integrations/scipy) includes a signal-processing example.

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

### SciPy and PyTorch CPU calls

On an AMD Ryzen 7 3700X, the [adapter benchmarks](benchmarks/results/3700x-v4/operators) showed **54.35% less elapsed time** by geometric mean across 1,712 warm, single-worker calls. The AVX2 build beat stock SciPy and PyTorch in **1,708 cases**. The [four slower calls](benchmarks/results/3700x-v4/operators#four-slower-cases-with-avx2) include two type I cosine transforms. The [128-bit build with the same scheduling flags](benchmarks/results/3700x-v4/operators#build-comparison) won 1,343 cases and saved 26.73% on the same CPU.

### Native and ten-project benchmarks

On the same Ryzen 7 3700X, [revision 3c25a5d](benchmarks/results/3700x-v4) won **600 of 608 host comparisons**. It cut time by over 5% in 591 cases, finished within 5% in ten and took over 5% longer in seven. The [per-project results](benchmarks/results/3700x-v4/SCORECARD.md#project-workloads) cover specific CPU operations. Whole-application gains depend on how much time those operations take.

In standalone tests, WhatTheFFT beat the fastest reference in **1,005 of 1,032 cases** and saved **37.55%** of execution time by geometric mean. Each direction includes 132 standard cases and 384 cases at 60 sampled lengths. Six sampled lengths had appeared in development. On the [other 54 lengths](benchmarks/results/3700x-v4#how-well-do-the-results-generalize), WhatTheFFT won 650 of 672 cases. All four libraries used one worker, unnormalized transforms and reusable plans.

| Reference | Forward wins | Time saved | Inverse wins | Time saved |
|---|---:|---:|---:|---:|
| FFTW 3.3.10 MEASURE | 505/516 | 47.3% | 507/516 | 49.5% |
| Intel oneMKL sequential | 516/516 | 60.7% | 516/516 | 60.7% |
| PocketFFT with plan cache | 512/516 | 66.7% | 513/516 | 64.3% |
| Fastest of the three per case | **501/516** | **37.2%** | **504/516** | **37.9%** |

[![Forward and inverse speedup by transform length](benchmarks/results/3700x-v4/speedup.png)](benchmarks/results/3700x-v4/SCORECARD.md)

See [all slower cases](benchmarks/results/3700x-v4/SCORECARD.md#standalone-ties-and-losses), [accuracy](benchmarks/results/3700x-v4/SCORECARD.md#independent-accuracy-checks), [the earlier same-case comparison](benchmarks/results/3700x-v2/CHANGES.md) and [how to reproduce the measurements](benchmarks). Benchmark your own CPU, sizes and layouts before enabling an adapter.

See [contributing and testing](CONTRIBUTING.md). The [license](LICENSE) allows redistribution and commercial use without an attribution condition. External programs and optional dependencies retain their own licenses.
