# SciPy and PyTorch adapter timings

Each case compares a stock CPU call to the same call with WhatTheFFT enabled. The geometric mean gives each case equal weight. Negative time saved means the adapter took longer. The 5% band counts faster by more than 5%, within 5% and slower by more than 5%.

Additional shapes and explicit normalization, seed `2322998016`.

## Change from the previous build

Each build is compared to its own stock measurements. The last column gives the relative reduction in the adapter-to-stock ratio.

| Scope | Previous wins | Current wins | Previous time saved | Current time saved | Reduction |
|---|---:|---:|---:|---:|---:|
| SciPy | 350/600 | 588/600 | +14.4% | +47.9% | +39.1% |
| SciPy Complex FFT | 63/80 | 80/80 | +39.2% | +51.1% | +19.5% |
| SciPy Real FFT | 70/80 | 80/80 | +38.6% | +53.0% | +23.5% |
| SciPy Hermitian FFT | 69/80 | 80/80 | +35.9% | +50.8% | +23.2% |
| SciPy Spectral estimates | 29/32 | 32/32 | +12.3% | +14.8% | +2.8% |
| SciPy STFT | 15/16 | 16/16 | +16.7% | +20.4% | +4.5% |
| SciPy DCT | 28/128 | 122/128 | -38.1% | +43.4% | +59.0% |
| SciPy DST | 26/128 | 122/128 | -34.6% | +45.5% | +59.5% |
| SciPy Hankel | 16/16 | 16/16 | +80.6% | +80.7% | +0.5% |
| SciPy Signal processing | 34/40 | 40/40 | +46.5% | +54.5% | +15.0% |
| PyTorch CPU | 158/256 | 249/256 | +24.7% | +57.7% | +43.8% |
| PyTorch CPU Complex FFT | 45/80 | 74/80 | +10.3% | +46.7% | +40.6% |
| PyTorch CPU Real FFT | 45/80 | 80/80 | +25.5% | +59.5% | +45.7% |
| PyTorch CPU Hermitian FFT | 55/80 | 80/80 | +32.6% | +63.2% | +45.4% |
| PyTorch CPU STFT | 13/16 | 15/16 | +42.5% | +66.6% | +42.0% |
| **All cases** | 508/856 | 837/856 | +17.6% | +51.0% | +40.6% |

## Across both adapters

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| scipy | 588/600 | +47.9% | 1.92× | 582 / 6 / 12 |
| torch | 249/256 | +57.7% | 2.36× | 249 / 1 / 6 |
| **All cases** | 837/856 | +51.0% | 2.04× | 831 / 7 / 18 |

## SciPy

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| Complex FFT | 80/80 | +51.1% | 2.04× | 79 / 1 / 0 |
| Real FFT | 80/80 | +53.0% | 2.13× | 80 / 0 / 0 |
| Hermitian FFT | 80/80 | +50.8% | 2.03× | 80 / 0 / 0 |
| Spectral estimates | 32/32 | +14.8% | 1.17× | 30 / 2 / 0 |
| STFT | 16/16 | +20.4% | 1.26× | 14 / 2 / 0 |
| DCT | 122/128 | +43.4% | 1.77× | 121 / 1 / 6 |
| DST | 122/128 | +45.5% | 1.83× | 122 / 0 / 6 |
| Hankel | 16/16 | +80.7% | 5.18× | 16 / 0 / 0 |
| Signal processing | 40/40 | +54.5% | 2.20× | 40 / 0 / 0 |
| **All cases** | 588/600 | +47.9% | 1.92× | 582 / 6 / 12 |

### Individual operations

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| fft | 16/16 | +56.8% | 2.31× | 16 / 0 / 0 |
| ifft | 16/16 | +57.7% | 2.36× | 16 / 0 / 0 |
| rfft | 16/16 | +53.0% | 2.13× | 16 / 0 / 0 |
| irfft | 16/16 | +54.5% | 2.20× | 16 / 0 / 0 |
| hfft | 16/16 | +52.3% | 2.10× | 16 / 0 / 0 |
| ihfft | 16/16 | +51.5% | 2.06× | 16 / 0 / 0 |
| fft2 | 12/12 | +45.4% | 1.83× | 11 / 1 / 0 |
| ifft2 | 12/12 | +46.1% | 1.86× | 12 / 0 / 0 |
| rfft2 | 12/12 | +55.1% | 2.23× | 12 / 0 / 0 |
| irfft2 | 12/12 | +55.8% | 2.26× | 12 / 0 / 0 |
| hfft2 | 12/12 | +53.8% | 2.16× | 12 / 0 / 0 |
| ihfft2 | 12/12 | +52.8% | 2.12× | 12 / 0 / 0 |
| fftn | 12/12 | +46.9% | 1.88× | 12 / 0 / 0 |
| ifftn | 12/12 | +47.5% | 1.91× | 12 / 0 / 0 |
| rfftn | 12/12 | +48.9% | 1.96× | 12 / 0 / 0 |
| irfftn | 12/12 | +49.8% | 1.99× | 12 / 0 / 0 |
| hfftn | 12/12 | +46.7% | 1.88× | 12 / 0 / 0 |
| ihfftn | 12/12 | +46.5% | 1.87× | 12 / 0 / 0 |
| welch | 8/8 | +16.0% | 1.19× | 8 / 0 / 0 |
| csd | 8/8 | +19.9% | 1.25× | 8 / 0 / 0 |
| spectrogram | 8/8 | +16.9% | 1.20× | 8 / 0 / 0 |
| periodogram | 8/8 | +5.8% | 1.06× | 6 / 2 / 0 |
| stft | 8/8 | +23.5% | 1.31× | 8 / 0 / 0 |
| istft | 8/8 | +17.2% | 1.21× | 6 / 2 / 0 |
| dct | 32/32 | +48.7% | 1.95× | 31 / 1 / 0 |
| idct | 32/32 | +49.0% | 1.96× | 32 / 0 / 0 |
| dst | 32/32 | +51.4% | 2.06× | 32 / 0 / 0 |
| idst | 32/32 | +51.4% | 2.06× | 32 / 0 / 0 |
| dctn | 29/32 | +37.2% | 1.59× | 29 / 0 / 3 |
| idctn | 29/32 | +37.5% | 1.60× | 29 / 0 / 3 |
| dstn | 29/32 | +38.3% | 1.62× | 29 / 0 / 3 |
| idstn | 29/32 | +39.3% | 1.65× | 29 / 0 / 3 |
| fht | 8/8 | +80.9% | 5.23× | 8 / 0 / 0 |
| ifht | 8/8 | +80.5% | 5.14× | 8 / 0 / 0 |
| fftconvolve | 8/8 | +61.2% | 2.57× | 8 / 0 / 0 |
| oaconvolve | 8/8 | +40.0% | 1.67× | 8 / 0 / 0 |
| correlate | 8/8 | +58.9% | 2.44× | 8 / 0 / 0 |
| resample | 8/8 | +56.5% | 2.30× | 8 / 0 / 0 |
| hilbert | 8/8 | +53.0% | 2.13× | 8 / 0 / 0 |
| **All cases** | 588/600 | +47.9% | 1.92× | 582 / 6 / 12 |

### Largest relative slowdowns

| Operation | Bits per scalar | Batch | Shape | Parameter | Stock µs | Adapter µs | Time saved |
|---|---:|---:|---|---|---:|---:|---:|
| dctn | 32 | 1 | 54x81 | 2 | 27.10 | 33.85 | -25.5% |
| idctn | 32 | 1 | 54x81 | 3 | 26.83 | 33.28 | -24.2% |
| idctn | 32 | 1 | 54x81 | 2 | 26.22 | 32.01 | -21.1% |
| dctn | 32 | 1 | 54x81 | 3 | 26.39 | 31.92 | -21.0% |
| dctn | 32 | 1 | 54x81 | 4 | 28.57 | 34.08 | -18.9% |
| idctn | 32 | 1 | 54x81 | 4 | 28.82 | 33.85 | -17.7% |
| dstn | 32 | 1 | 54x81 | 2 | 27.59 | 32.45 | -17.7% |
| idstn | 32 | 1 | 54x81 | 3 | 27.63 | 32.34 | -17.2% |
| dstn | 32 | 1 | 54x81 | 3 | 27.70 | 32.04 | -15.9% |
| idstn | 32 | 1 | 54x81 | 2 | 27.71 | 31.76 | -15.0% |

## PyTorch CPU

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| Complex FFT | 74/80 | +46.7% | 1.88× | 74 / 1 / 5 |
| Real FFT | 80/80 | +59.5% | 2.47× | 80 / 0 / 0 |
| Hermitian FFT | 80/80 | +63.2% | 2.72× | 80 / 0 / 0 |
| STFT | 15/16 | +66.6% | 3.00× | 15 / 0 / 1 |
| **All cases** | 249/256 | +57.7% | 2.36× | 249 / 1 / 6 |

### Individual operations

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| fft | 16/16 | +60.1% | 2.50× | 16 / 0 / 0 |
| ifft | 16/16 | +60.8% | 2.55× | 16 / 0 / 0 |
| rfft | 16/16 | +65.6% | 2.90× | 16 / 0 / 0 |
| irfft | 16/16 | +66.3% | 2.97× | 16 / 0 / 0 |
| hfft | 16/16 | +70.0% | 3.34× | 16 / 0 / 0 |
| ihfft | 16/16 | +64.1% | 2.78× | 16 / 0 / 0 |
| fft2 | 10/12 | +35.6% | 1.55× | 10 / 1 / 1 |
| ifft2 | 10/12 | +35.7% | 1.55× | 10 / 0 / 2 |
| rfft2 | 12/12 | +48.1% | 1.93× | 12 / 0 / 0 |
| irfft2 | 12/12 | +57.9% | 2.38× | 12 / 0 / 0 |
| hfft2 | 12/12 | +62.8% | 2.69× | 12 / 0 / 0 |
| ihfft2 | 12/12 | +55.4% | 2.24× | 12 / 0 / 0 |
| fftn | 11/12 | +34.0% | 1.52× | 11 / 0 / 1 |
| ifftn | 11/12 | +34.6% | 1.53× | 11 / 0 / 1 |
| rfftn | 12/12 | +48.1% | 1.92× | 12 / 0 / 0 |
| irfftn | 12/12 | +62.5% | 2.67× | 12 / 0 / 0 |
| hfftn | 12/12 | +64.9% | 2.85× | 12 / 0 / 0 |
| ihfftn | 12/12 | +57.0% | 2.32× | 12 / 0 / 0 |
| stft | 7/8 | +52.2% | 2.09× | 7 / 0 / 1 |
| istft | 8/8 | +76.7% | 4.29× | 8 / 0 / 0 |
| **All cases** | 249/256 | +57.7% | 2.36× | 249 / 1 / 6 |

### Largest relative slowdowns

| Operation | Bits per scalar | Batch | Shape | Parameter | Stock µs | Adapter µs | Time saved |
|---|---:|---:|---|---|---:|---:|---:|
| fftn | 64 | 1 | 7x13x27 | ortho | 24.70 | 28.32 | -14.8% |
| ifft2 | 64 | 6 | 35x11 | forward | 18.55 | 21.23 | -14.5% |
| fft2 | 64 | 6 | 35x11 | forward | 18.57 | 21.05 | -13.7% |
| ifftn | 64 | 1 | 7x13x27 | ortho | 25.09 | 28.15 | -12.8% |
| ifft2 | 32 | 6 | 35x11 | forward | 18.89 | 20.50 | -9.2% |
| stft | 32 | 1 | 5000 | nfft=128 win=128 hop=25 | 49.43 | 52.95 | -5.9% |
| fft2 | 32 | 6 | 35x11 | forward | 19.63 | 20.72 | -4.8% |

## Output checks

All 856 cases executed at least one native transform. Before timing, compare shapes, dtypes and relative L2 errors, including tuple outputs. The largest relative errors by precision were

- 32-bit scalars 4.46e-07
- 64-bit scalars 9.62e-16
