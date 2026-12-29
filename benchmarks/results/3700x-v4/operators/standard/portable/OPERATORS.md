# SciPy and PyTorch adapter timings

Each case compares a stock CPU call to the same call with WhatTheFFT enabled. The geometric mean gives each case equal weight. Negative time saved means the adapter took longer. The 5% band counts faster by more than 5%, within 5% and slower by more than 5%.

## Across both adapters

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| scipy | 494/600 | +26.9% | 1.37× | 467 / 45 / 88 |
| torch | 178/256 | +25.1% | 1.33× | 166 / 24 / 66 |
| **All cases** | 672/856 | +26.3% | 1.36× | 633 / 69 / 154 |

## SciPy

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| Complex FFT | 60/80 | +18.9% | 1.23× | 53 / 11 / 16 |
| Real FFT | 58/80 | +22.3% | 1.29× | 56 / 9 / 15 |
| Hermitian FFT | 56/80 | +20.3% | 1.25× | 53 / 7 / 20 |
| Spectral estimates | 26/32 | +14.9% | 1.18× | 20 / 7 / 5 |
| STFT | 13/16 | +19.1% | 1.24× | 11 / 2 / 3 |
| DCT | 114/128 | +29.5% | 1.42× | 114 / 0 / 14 |
| DST | 115/128 | +28.1% | 1.39× | 113 / 3 / 12 |
| Hankel | 16/16 | +77.8% | 4.51× | 16 / 0 / 0 |
| Signal processing | 36/40 | +28.0% | 1.39× | 31 / 6 / 3 |
| **All cases** | 494/600 | +26.9% | 1.37× | 467 / 45 / 88 |

### Individual operations

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| fft | 13/16 | +27.3% | 1.38× | 11 / 3 / 2 |
| ifft | 14/16 | +30.1% | 1.43× | 12 / 2 / 2 |
| rfft | 13/16 | +26.4% | 1.36× | 13 / 1 / 2 |
| irfft | 14/16 | +29.8% | 1.42× | 13 / 2 / 1 |
| hfft | 12/16 | +25.6% | 1.34× | 12 / 2 / 2 |
| ihfft | 14/16 | +27.1% | 1.37× | 13 / 1 / 2 |
| fft2 | 10/12 | +23.0% | 1.30× | 10 / 2 / 0 |
| ifft2 | 11/12 | +24.2% | 1.32× | 10 / 2 / 0 |
| rfft2 | 10/12 | +30.9% | 1.45× | 10 / 1 / 1 |
| irfft2 | 11/12 | +33.4% | 1.50× | 11 / 1 / 0 |
| hfft2 | 10/12 | +30.1% | 1.43× | 10 / 0 / 2 |
| ihfft2 | 10/12 | +30.6% | 1.44× | 10 / 1 / 1 |
| fftn | 6/12 | -3.2% | 0.97× | 4 / 2 / 6 |
| ifftn | 6/12 | -1.0% | 0.99× | 6 / 0 / 6 |
| rfftn | 5/12 | +0.2% | 1.00× | 4 / 2 / 6 |
| irfftn | 5/12 | +2.0% | 1.02× | 5 / 2 / 5 |
| hfftn | 5/12 | -2.6% | 0.98× | 4 / 1 / 7 |
| ihfftn | 5/12 | -0.4% | 1.00× | 4 / 2 / 6 |
| welch | 6/8 | +15.4% | 1.18× | 6 / 0 / 2 |
| csd | 6/8 | +16.8% | 1.20× | 5 / 2 / 1 |
| spectrogram | 6/8 | +14.6% | 1.17× | 5 / 1 / 2 |
| periodogram | 8/8 | +12.9% | 1.15× | 4 / 4 / 0 |
| stft | 5/8 | +20.5% | 1.26× | 5 / 0 / 3 |
| istft | 8/8 | +17.7% | 1.21× | 6 / 2 / 0 |
| dct | 28/32 | +24.8% | 1.33× | 28 / 0 / 4 |
| idct | 28/32 | +25.0% | 1.33× | 28 / 0 / 4 |
| dst | 26/32 | +19.5% | 1.24× | 26 / 1 / 5 |
| idst | 27/32 | +19.7% | 1.25× | 26 / 1 / 5 |
| dctn | 29/32 | +33.4% | 1.50× | 29 / 0 / 3 |
| idctn | 29/32 | +34.1% | 1.52× | 29 / 0 / 3 |
| dstn | 31/32 | +35.2% | 1.54× | 31 / 0 / 1 |
| idstn | 31/32 | +36.1% | 1.57× | 30 / 1 / 1 |
| fht | 8/8 | +78.2% | 4.58× | 8 / 0 / 0 |
| ifht | 8/8 | +77.5% | 4.44× | 8 / 0 / 0 |
| fftconvolve | 7/8 | +33.3% | 1.50× | 6 / 2 / 0 |
| oaconvolve | 8/8 | +11.9% | 1.14× | 6 / 2 / 0 |
| correlate | 7/8 | +31.8% | 1.47× | 6 / 1 / 1 |
| resample | 7/8 | +33.8% | 1.51× | 6 / 1 / 1 |
| hilbert | 7/8 | +27.1% | 1.37× | 7 / 0 / 1 |
| **All cases** | 494/600 | +26.9% | 1.37× | 467 / 45 / 88 |

### Largest relative slowdowns

| Operation | Bits per scalar | Batch | Shape | Parameter | Stock µs | Adapter µs | Time saved |
|---|---:|---:|---|---|---:|---:|---:|
| fftn | 32 | 1 | 15x23x65 | backward | 247.82 | 520.60 | -106.7% |
| ifftn | 32 | 1 | 15x23x65 | backward | 258.57 | 518.53 | -100.9% |
| idst | 32 | 8 | 480 | 1 | 26.46 | 51.88 | -96.7% |
| dst | 32 | 8 | 480 | 1 | 26.51 | 52.28 | -95.3% |
| hfftn | 32 | 1 | 15x23x65 | backward | 140.63 | 260.50 | -86.7% |
| rfftn | 32 | 1 | 15x23x65 | backward | 141.13 | 256.84 | -83.5% |
| dst | 64 | 8 | 480 | 1 | 45.75 | 83.21 | -81.4% |
| idst | 64 | 8 | 480 | 1 | 45.74 | 82.61 | -78.9% |
| irfftn | 32 | 1 | 15x23x65 | backward | 145.83 | 258.55 | -74.9% |
| ihfftn | 32 | 1 | 15x23x65 | backward | 147.11 | 252.91 | -73.8% |

## PyTorch CPU

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| Complex FFT | 41/80 | +4.8% | 1.05× | 36 / 11 / 33 |
| Real FFT | 60/80 | +28.5% | 1.40× | 57 / 5 / 18 |
| Hermitian FFT | 64/80 | +36.6% | 1.58× | 61 / 7 / 12 |
| STFT | 13/16 | +34.1% | 1.52× | 12 / 1 / 3 |
| **All cases** | 178/256 | +25.1% | 1.33× | 166 / 24 / 66 |

### Individual operations

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| fft | 12/16 | +24.6% | 1.33× | 11 / 1 / 4 |
| ifft | 12/16 | +25.8% | 1.35× | 11 / 3 / 2 |
| rfft | 13/16 | +40.7% | 1.69× | 12 / 1 / 3 |
| irfft | 13/16 | +42.0% | 1.72× | 13 / 2 / 1 |
| hfft | 14/16 | +48.7% | 1.95× | 14 / 1 / 1 |
| ihfft | 13/16 | +40.9% | 1.69× | 12 / 2 / 2 |
| fft2 | 6/12 | +2.5% | 1.03× | 5 / 3 / 4 |
| ifft2 | 7/12 | +5.1% | 1.05× | 5 / 3 / 4 |
| rfft2 | 8/12 | +11.7% | 1.13× | 8 / 0 / 4 |
| irfft2 | 12/12 | +40.0% | 1.67× | 11 / 1 / 0 |
| hfft2 | 11/12 | +43.6% | 1.77× | 11 / 1 / 0 |
| ihfft2 | 10/12 | +33.6% | 1.51× | 10 / 0 / 2 |
| fftn | 2/12 | -32.0% | 0.76× | 2 / 0 / 10 |
| ifftn | 2/12 | -27.8% | 0.78× | 2 / 1 / 9 |
| rfftn | 4/12 | -12.6% | 0.89× | 4 / 0 / 8 |
| irfftn | 10/12 | +26.1% | 1.35× | 9 / 1 / 2 |
| hfftn | 9/12 | +29.4% | 1.42× | 9 / 1 / 2 |
| ihfftn | 7/12 | +10.7% | 1.12× | 5 / 2 / 5 |
| stft | 5/8 | +11.4% | 1.13× | 4 / 1 / 3 |
| istft | 8/8 | +51.0% | 2.04× | 8 / 0 / 0 |
| **All cases** | 178/256 | +25.1% | 1.33× | 166 / 24 / 66 |

### Largest relative slowdowns

| Operation | Bits per scalar | Batch | Shape | Parameter | Stock µs | Adapter µs | Time saved |
|---|---:|---:|---|---|---:|---:|---:|
| fftn | 64 | 1 | 15x23x65 | backward | 275.16 | 595.63 | -108.8% |
| fftn | 32 | 1 | 15x23x65 | backward | 251.80 | 519.60 | -106.2% |
| ifftn | 64 | 1 | 15x23x65 | backward | 312.63 | 637.45 | -100.7% |
| ifftn | 32 | 1 | 15x23x65 | backward | 264.46 | 517.27 | -97.6% |
| fftn | 32 | 1 | 32x32x32 | backward | 128.97 | 236.25 | -82.7% |
| ifftn | 32 | 1 | 32x32x32 | backward | 139.23 | 233.80 | -69.2% |
| fftn | 32 | 1 | 13x15x21 | backward | 44.46 | 70.18 | -57.7% |
| fftn | 32 | 1 | 8x16x32 | backward | 25.33 | 40.07 | -57.4% |
| rfftn | 32 | 1 | 15x23x65 | backward | 160.09 | 250.14 | -56.4% |
| rfftn | 32 | 1 | 13x15x21 | backward | 31.66 | 48.75 | -54.5% |

## Output checks

All 856 cases executed at least one native transform. Before timing, compare shapes, dtypes and relative L2 errors, including tuple outputs. The largest relative errors by precision were

- 32-bit scalars 4.43e-07
- 64-bit scalars 9.84e-16
