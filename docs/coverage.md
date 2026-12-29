# What runs through WhatTheFFT?

The core accepts float32, float64 and their complex counterparts on CPU. Each plan uses one worker. Plans support powers of two, mixed radices and prime lengths. See the [transform contract](api.md) for shape limits, buffers and normalization.

## Choosing the transform

| Need | Entry points | Detail |
| --- | --- | --- |
| Complex forward or inverse | `fft`, `ifft`, `fft2`, `ifft2`, `fftn`, `ifftn` | Use `n` to crop or zero-pad one axis, or `s` for multiple axes |
| Real signal and compact spectrum | `rfft`, `irfft` and their `2` and `n` forms | For an odd original length, tell the inverse the full length |
| Compact Hermitian signal and real spectrum | `hfft`, `ihfft` and their `2` and `n` forms | For an odd full length, tell the forward transform that length |
| Frame length for a spectrogram | SciPy `nfft` or PyTorch `n_fft` | Can exceed the window length. Pass the same length to the inverse |
| Sine or cosine series | `dst`, `idst`, `dct`, `idct` and their `n` forms | Types I–IV, optional endpoint weights and inverse normalization. The native multidimensional plan also accepts different bases along different axes |
| Logarithmic radial grid | `fht`, `ifht`, `fhtoffset` | Requires SciPy’s special functions for the filter coefficients |
| Batches and reusable outputs | `Plan`, `R2RPlan`, `out=`, `wtfft_many`, `wtfft_many_strided` | Separate Python outputs, native in-place or out-of-place. Strides between frames are in bytes |
| Nonuniform points | Separate NUFFT problem | The `nfft` frame parameter and `fftn` both assume uniform sampling |

In the SciPy context, use `only=True` to detect unsupported dispatch. For the eager PyTorch mode use `strict=True` and inspect `mode.calls`. A framework may also have internal paths that bypass its public FFT dispatch. The [signal tests](../tests/test_signal.py) count native executions to catch this.

## Coverage across the ten projects

Each entry links to installation instructions, source revision details and rollback steps. The two scoped Python adapters leave the framework installation unchanged. Other integrations require an explicit build option, header or local patch.

| Host | Exercised operations | Boundary |
| --- | --- | --- |
| [SciPy](../integrations/scipy) | All 28 dispatchable transform names. Signal tests cover STFT and ISTFT, Welch, CSD, periodograms, spectrograms, Hilbert, resampling, correlation, convolution and overlap-add | NumPy inputs with one worker. Host owns windowing, filtering, scheduling and padding policy |
| [PyTorch](../integrations/pytorch) | 18 FFT names, STFT and ISTFT, real and complex windows, gradients, strided CPU inputs and inference destinations | Eager CPU. Device kernels, graph capture and distributed tensors stay with PyTorch |
| [FFmpeg](../integrations/ffmpeg) | AVTX forward and inverse complex FFT and even real DFT, float and double, `afftdn` and `afir` | Aligned contiguous out-of-place calls from 256 through 1,048,576. Other codelets, including MDCT, use FFmpeg |
| [GNU Radio](../integrations/gnuradio) | Real and complex single-precision gr-fft classes, forward and reverse, one or eight inputs | CPU transforms. The probe omits the device, stream scheduler and radio I/O |
| [LAMMPS](../integrations/lammps) | KSPACE double-precision CPU transforms in a 3D PPPM simulation at one and two MPI ranks | LAMMPS owns grid remapping and MPI communication. Accelerator libraries stay separate |
| [OpenCV](../integrations/opencv) | `cv::dft` rows and 2D matrices, complex, real full and packed CCS spectra, scaled inverses | External CPU HAL for supported layouts. Nonzero-row hints and unsupported views fall back. Benchmarks disable IPP and OpenCL |
| [JUCE](../integrations/juce) | juce_dsp complex, compact real and full real forward and inverse transforms | Linux single-precision comparison against FFTFallback. Higher-priority platform engines keep precedence |
| [FLINT](../integrations/flint) | Precomputed approximate double-complex generic DFT, both signs | Default roots, AUTO and zero flags. Exact arithmetic and modular transforms stay in FLINT |
| [Audacity](../integrations/audacity) | Power-of-two RealFFTf analysis, synthesis, windowing, packing and reordering | Local path in RealFFTf. Other consumers of PFFFT are separate |
| [Blender](../integrations/blender) | Compact 2D real inverse and Ocean height and eight-field simulation | Synchronous one-worker Ocean probe. Other FFTW users in Blender remain unchanged |

## Reproducing checks

```sh
python -m pip install ".[test,torch]"
python -m pytest -q
cmake -S . -B build/check -DCMAKE_BUILD_TYPE=Release -DWTFFT_TESTS=ON -DBUILD_SHARED_LIBS=ON
cmake --build build/check --parallel 4
ctest --test-dir build/check --output-on-failure
# Linux shared library path
python tests/check_abi.py build/check/libwhatthefft.so --full --max-power 22
```

To check portable kernels, configure a fresh build with `-DWTFFT_AVX2=OFF`. Add `-DWTFFT_SIMD128=OFF` to test the scalar fallback. The [integration runner](../integrations) tests the pinned upstream sources. The [CPU scorecard](../benchmarks/results/3700x-v4/SCORECARD.md) records a specific revision and workloads. New API coverage is independent of those timing results.
