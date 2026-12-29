# SciPy and PyTorch adapter timings

Each case compares a stock CPU call to the same call with WhatTheFFT enabled. The geometric mean gives each case equal weight. Negative time saved means the adapter took longer. The 5% band counts faster by more than 5%, within 5% and slower by more than 5%.

## Change from the previous build

Each build is compared to its own stock measurements. The last column gives the relative reduction in the adapter-to-stock ratio.

| Scope | Previous wins | Current wins | Previous time saved | Current time saved | Reduction |
|---|---:|---:|---:|---:|---:|
| SciPy | 600/600 | 600/600 | +50.4% | +51.8% | +2.9% |
| SciPy Complex FFT | 80/80 | 80/80 | +56.3% | +57.6% | +2.9% |
| SciPy Real FFT | 80/80 | 80/80 | +56.6% | +57.4% | +2.0% |
| SciPy Hermitian FFT | 80/80 | 80/80 | +53.9% | +54.6% | +1.6% |
| SciPy Spectral estimates | 32/32 | 32/32 | +33.2% | +33.9% | +1.0% |
| SciPy STFT | 16/16 | 16/16 | +38.6% | +39.0% | +0.7% |
| SciPy DCT | 128/128 | 128/128 | +43.4% | +45.8% | +4.3% |
| SciPy DST | 128/128 | 128/128 | +43.3% | +45.6% | +4.1% |
| SciPy Hankel | 16/16 | 16/16 | +82.8% | +82.9% | +0.6% |
| SciPy Signal processing | 40/40 | 40/40 | +54.2% | +55.4% | +2.5% |
| PyTorch CPU | 256/256 | 255/256 | +58.6% | +59.6% | +2.5% |
| PyTorch CPU Complex FFT | 80/80 | 79/80 | +50.0% | +51.4% | +2.8% |
| PyTorch CPU Real FFT | 80/80 | 80/80 | +60.2% | +61.2% | +2.6% |
| PyTorch CPU Hermitian FFT | 80/80 | 80/80 | +63.2% | +64.1% | +2.3% |
| PyTorch CPU STFT | 16/16 | 16/16 | +64.1% | +64.5% | +1.1% |
| **All cases** | 856/856 | 855/856 | +53.0% | +54.3% | +2.8% |

## Across both adapters

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| scipy | 600/600 | +51.8% | 2.08× | 598 / 2 / 0 |
| torch | 255/256 | +59.6% | 2.47× | 255 / 1 / 0 |
| **All cases** | 855/856 | +54.3% | 2.19× | 853 / 3 / 0 |

## SciPy

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| Complex FFT | 80/80 | +57.6% | 2.36× | 79 / 1 / 0 |
| Real FFT | 80/80 | +57.4% | 2.35× | 80 / 0 / 0 |
| Hermitian FFT | 80/80 | +54.6% | 2.20× | 80 / 0 / 0 |
| Spectral estimates | 32/32 | +33.9% | 1.51× | 31 / 1 / 0 |
| STFT | 16/16 | +39.0% | 1.64× | 16 / 0 / 0 |
| DCT | 128/128 | +45.8% | 1.85× | 128 / 0 / 0 |
| DST | 128/128 | +45.6% | 1.84× | 128 / 0 / 0 |
| Hankel | 16/16 | +82.9% | 5.85× | 16 / 0 / 0 |
| Signal processing | 40/40 | +55.4% | 2.24× | 40 / 0 / 0 |
| **All cases** | 600/600 | +51.8% | 2.08× | 598 / 2 / 0 |

### Individual operations

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| fft | 16/16 | +60.5% | 2.53× | 16 / 0 / 0 |
| ifft | 16/16 | +61.6% | 2.60× | 16 / 0 / 0 |
| rfft | 16/16 | +57.6% | 2.36× | 16 / 0 / 0 |
| irfft | 16/16 | +59.0% | 2.44× | 16 / 0 / 0 |
| hfft | 16/16 | +55.2% | 2.23× | 16 / 0 / 0 |
| ihfft | 16/16 | +55.1% | 2.23× | 16 / 0 / 0 |
| fft2 | 12/12 | +59.9% | 2.49× | 12 / 0 / 0 |
| ifft2 | 12/12 | +59.9% | 2.50× | 12 / 0 / 0 |
| rfft2 | 12/12 | +61.6% | 2.61× | 12 / 0 / 0 |
| irfft2 | 12/12 | +62.9% | 2.70× | 12 / 0 / 0 |
| hfft2 | 12/12 | +59.4% | 2.47× | 12 / 0 / 0 |
| ihfft2 | 12/12 | +60.3% | 2.52× | 12 / 0 / 0 |
| fftn | 12/12 | +49.6% | 1.98× | 11 / 1 / 0 |
| ifftn | 12/12 | +49.9% | 2.00× | 12 / 0 / 0 |
| rfftn | 12/12 | +50.2% | 2.01× | 12 / 0 / 0 |
| irfftn | 12/12 | +50.9% | 2.04× | 12 / 0 / 0 |
| hfftn | 12/12 | +47.8% | 1.92× | 12 / 0 / 0 |
| ihfftn | 12/12 | +48.0% | 1.92× | 12 / 0 / 0 |
| welch | 8/8 | +37.6% | 1.60× | 8 / 0 / 0 |
| csd | 8/8 | +41.0% | 1.69× | 8 / 0 / 0 |
| spectrogram | 8/8 | +38.7% | 1.63× | 8 / 0 / 0 |
| periodogram | 8/8 | +15.5% | 1.18× | 7 / 1 / 0 |
| stft | 8/8 | +43.8% | 1.78× | 8 / 0 / 0 |
| istft | 8/8 | +33.8% | 1.51× | 8 / 0 / 0 |
| dct | 32/32 | +45.6% | 1.84× | 32 / 0 / 0 |
| idct | 32/32 | +46.7% | 1.88× | 32 / 0 / 0 |
| dst | 32/32 | +45.6% | 1.84× | 32 / 0 / 0 |
| idst | 32/32 | +45.1% | 1.82× | 32 / 0 / 0 |
| dctn | 32/32 | +45.3% | 1.83× | 32 / 0 / 0 |
| idctn | 32/32 | +45.7% | 1.84× | 32 / 0 / 0 |
| dstn | 32/32 | +46.2% | 1.86× | 32 / 0 / 0 |
| idstn | 32/32 | +45.6% | 1.84× | 32 / 0 / 0 |
| fht | 8/8 | +83.5% | 6.07× | 8 / 0 / 0 |
| ifht | 8/8 | +82.3% | 5.64× | 8 / 0 / 0 |
| fftconvolve | 8/8 | +60.3% | 2.52× | 8 / 0 / 0 |
| oaconvolve | 8/8 | +41.6% | 1.71× | 8 / 0 / 0 |
| correlate | 8/8 | +57.7% | 2.36× | 8 / 0 / 0 |
| resample | 8/8 | +59.3% | 2.46× | 8 / 0 / 0 |
| hilbert | 8/8 | +55.5% | 2.25× | 8 / 0 / 0 |
| **All cases** | 600/600 | +51.8% | 2.08× | 598 / 2 / 0 |

No slower median ratios in this group.

## PyTorch CPU

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| Complex FFT | 79/80 | +51.4% | 2.06× | 79 / 1 / 0 |
| Real FFT | 80/80 | +61.2% | 2.58× | 80 / 0 / 0 |
| Hermitian FFT | 80/80 | +64.1% | 2.78× | 80 / 0 / 0 |
| STFT | 16/16 | +64.5% | 2.82× | 16 / 0 / 0 |
| **All cases** | 255/256 | +59.6% | 2.47× | 255 / 1 / 0 |

### Individual operations

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| fft | 16/16 | +60.0% | 2.50× | 16 / 0 / 0 |
| ifft | 16/16 | +60.6% | 2.54× | 16 / 0 / 0 |
| rfft | 16/16 | +65.8% | 2.92× | 16 / 0 / 0 |
| irfft | 16/16 | +66.7% | 3.00× | 16 / 0 / 0 |
| hfft | 16/16 | +69.2% | 3.25× | 16 / 0 / 0 |
| ihfft | 16/16 | +64.0% | 2.78× | 16 / 0 / 0 |
| fft2 | 12/12 | +51.0% | 2.04× | 12 / 0 / 0 |
| ifft2 | 12/12 | +52.0% | 2.08× | 12 / 0 / 0 |
| rfft2 | 12/12 | +52.6% | 2.11× | 12 / 0 / 0 |
| irfft2 | 12/12 | +67.0% | 3.03× | 12 / 0 / 0 |
| hfft2 | 12/12 | +68.4% | 3.16× | 12 / 0 / 0 |
| ihfft2 | 12/12 | +62.8% | 2.69× | 12 / 0 / 0 |
| fftn | 11/12 | +35.4% | 1.55× | 11 / 1 / 0 |
| ifftn | 12/12 | +36.7% | 1.58× | 12 / 0 / 0 |
| rfftn | 12/12 | +43.3% | 1.76× | 12 / 0 / 0 |
| irfftn | 12/12 | +63.0% | 2.71× | 12 / 0 / 0 |
| hfftn | 12/12 | +63.3% | 2.73× | 12 / 0 / 0 |
| ihfftn | 12/12 | +52.7% | 2.12× | 12 / 0 / 0 |
| stft | 8/8 | +53.3% | 2.14× | 8 / 0 / 0 |
| istft | 8/8 | +73.0% | 3.71× | 8 / 0 / 0 |
| **All cases** | 255/256 | +59.6% | 2.47× | 255 / 1 / 0 |

### Largest relative slowdowns

| Operation | Bits per scalar | Batch | Shape | Parameter | Stock µs | Adapter µs | Time saved |
|---|---:|---:|---|---|---:|---:|---:|
| fftn | 32 | 1 | 13x15x21 | backward | 47.87 | 53.91 | -3.4% |

## Output checks

All 856 cases executed at least one native transform. Before timing, compare shapes, dtypes and relative L2 errors, including tuple outputs. The largest relative errors by precision were

- 32-bit scalars 3.95e-07
- 64-bit scalars 1.03e-15
