# SciPy and PyTorch adapter timings

Each case compares a stock CPU call to the same call with WhatTheFFT enabled. The geometric mean gives each case equal weight. Negative time saved means the adapter took longer. The 5% band counts faster by more than 5%, within 5% and slower by more than 5%.

## Across both adapters

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| scipy | 490/600 | +27.2% | 1.37× | 463 / 49 / 88 |
| torch | 174/256 | +23.9% | 1.31× | 160 / 26 / 70 |
| **All cases** | 664/856 | +26.3% | 1.36× | 623 / 75 / 158 |

## SciPy

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| Complex FFT | 58/80 | +19.4% | 1.24× | 52 / 11 / 17 |
| Real FFT | 59/80 | +22.7% | 1.29× | 55 / 7 / 18 |
| Hermitian FFT | 57/80 | +21.1% | 1.27× | 53 / 9 / 18 |
| Spectral estimates | 25/32 | +14.5% | 1.17× | 23 / 3 / 6 |
| STFT | 14/16 | +16.8% | 1.20× | 11 / 3 / 2 |
| DCT | 113/128 | +30.2% | 1.43× | 110 / 4 / 14 |
| DST | 112/128 | +28.6% | 1.40× | 112 / 4 / 12 |
| Hankel | 16/16 | +77.5% | 4.45× | 16 / 0 / 0 |
| Signal processing | 36/40 | +27.8% | 1.38× | 31 / 8 / 1 |
| **All cases** | 490/600 | +27.2% | 1.37× | 463 / 49 / 88 |

### Individual operations

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| fft | 14/16 | +27.3% | 1.38× | 12 / 2 / 2 |
| ifft | 14/16 | +30.4% | 1.44× | 12 / 2 / 2 |
| rfft | 13/16 | +26.3% | 1.36× | 12 / 1 / 3 |
| irfft | 14/16 | +29.5% | 1.42× | 13 / 2 / 1 |
| hfft | 13/16 | +26.4% | 1.36× | 12 / 2 / 2 |
| ihfft | 14/16 | +27.6% | 1.38× | 13 / 1 / 2 |
| fft2 | 10/12 | +24.4% | 1.32× | 10 / 1 / 1 |
| ifft2 | 11/12 | +26.2% | 1.35× | 10 / 2 / 0 |
| rfft2 | 10/12 | +31.8% | 1.47× | 9 / 2 / 1 |
| irfft2 | 11/12 | +35.3% | 1.55× | 11 / 0 / 1 |
| hfft2 | 10/12 | +31.7% | 1.46× | 10 / 1 / 1 |
| ihfft2 | 10/12 | +31.3% | 1.46× | 9 / 2 / 1 |
| fftn | 4/12 | -3.7% | 0.96× | 4 / 2 / 6 |
| ifftn | 5/12 | -1.7% | 0.98× | 4 / 2 / 6 |
| rfftn | 5/12 | -0.9% | 0.99× | 5 / 1 / 6 |
| irfftn | 6/12 | +3.6% | 1.04× | 5 / 1 / 6 |
| hfftn | 5/12 | -1.2% | 0.99× | 5 / 1 / 6 |
| ihfftn | 5/12 | -0.6% | 0.99× | 4 / 2 / 6 |
| welch | 6/8 | +14.2% | 1.17× | 6 / 1 / 1 |
| csd | 5/8 | +14.4% | 1.17× | 5 / 0 / 3 |
| spectrogram | 6/8 | +16.1% | 1.19× | 6 / 0 / 2 |
| periodogram | 8/8 | +13.0% | 1.15× | 6 / 2 / 0 |
| stft | 6/8 | +16.8% | 1.20× | 6 / 0 / 2 |
| istft | 8/8 | +16.9% | 1.20× | 5 / 3 / 0 |
| dct | 27/32 | +23.9% | 1.31× | 26 / 2 / 4 |
| idct | 28/32 | +24.8% | 1.33× | 28 / 0 / 4 |
| dst | 26/32 | +19.4% | 1.24× | 26 / 1 / 5 |
| idst | 26/32 | +19.6% | 1.24× | 26 / 1 / 5 |
| dctn | 29/32 | +35.4% | 1.55× | 28 / 1 / 3 |
| idctn | 29/32 | +35.8% | 1.56× | 28 / 1 / 3 |
| dstn | 30/32 | +36.3% | 1.57× | 30 / 1 / 1 |
| idstn | 30/32 | +36.9% | 1.59× | 30 / 1 / 1 |
| fht | 8/8 | +77.9% | 4.53× | 8 / 0 / 0 |
| ifht | 8/8 | +77.1% | 4.37× | 8 / 0 / 0 |
| fftconvolve | 7/8 | +32.9% | 1.49× | 6 / 2 / 0 |
| oaconvolve | 8/8 | +12.3% | 1.14× | 6 / 2 / 0 |
| correlate | 7/8 | +32.3% | 1.48× | 6 / 2 / 0 |
| resample | 7/8 | +32.6% | 1.48× | 6 / 2 / 0 |
| hilbert | 7/8 | +26.6% | 1.36× | 7 / 0 / 1 |
| **All cases** | 490/600 | +27.2% | 1.37× | 463 / 49 / 88 |

### Largest relative slowdowns

| Operation | Bits per scalar | Batch | Shape | Parameter | Stock µs | Adapter µs | Time saved |
|---|---:|---:|---|---|---:|---:|---:|
| fftn | 32 | 1 | 15x23x65 | backward | 249.68 | 570.62 | -124.4% |
| ifftn | 32 | 1 | 15x23x65 | backward | 262.64 | 559.65 | -115.4% |
| hfftn | 32 | 1 | 15x23x65 | backward | 144.21 | 284.80 | -101.2% |
| dst | 32 | 8 | 480 | 1 | 27.40 | 54.17 | -99.5% |
| idst | 32 | 8 | 480 | 1 | 26.86 | 53.42 | -98.2% |
| stft | 32 | 1 | 48000 | nfft=1024 win=1024 hop=256 | 2041.82 | 3311.88 | -94.2% |
| rfftn | 32 | 1 | 15x23x65 | backward | 141.68 | 272.58 | -91.5% |
| ihfftn | 32 | 1 | 15x23x65 | backward | 146.24 | 276.95 | -89.8% |
| irfftn | 32 | 1 | 15x23x65 | backward | 149.93 | 280.74 | -87.8% |
| idst | 64 | 8 | 480 | 1 | 45.89 | 82.47 | -80.4% |

## PyTorch CPU

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| Complex FFT | 39/80 | +2.8% | 1.03× | 34 / 11 / 35 |
| Real FFT | 57/80 | +27.4% | 1.38× | 55 / 6 / 19 |
| Hermitian FFT | 65/80 | +35.3% | 1.55× | 59 / 8 / 13 |
| STFT | 13/16 | +36.1% | 1.56× | 12 / 1 / 3 |
| **All cases** | 174/256 | +23.9% | 1.31× | 160 / 26 / 70 |

### Individual operations

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| fft | 12/16 | +23.9% | 1.31× | 11 / 2 / 3 |
| ifft | 12/16 | +25.0% | 1.33× | 11 / 3 / 2 |
| rfft | 12/16 | +39.8% | 1.66× | 11 / 2 / 3 |
| irfft | 13/16 | +41.9% | 1.72× | 13 / 2 / 1 |
| hfft | 15/16 | +48.4% | 1.94× | 14 / 1 / 1 |
| ihfft | 13/16 | +39.7% | 1.66× | 11 / 3 / 2 |
| fft2 | 5/12 | +0.0% | 1.00× | 4 / 2 / 6 |
| ifft2 | 6/12 | +3.6% | 1.04× | 4 / 4 / 4 |
| rfft2 | 8/12 | +9.6% | 1.11× | 8 / 0 / 4 |
| irfft2 | 11/12 | +39.3% | 1.65× | 11 / 1 / 0 |
| hfft2 | 11/12 | +42.5% | 1.74× | 11 / 0 / 1 |
| ihfft2 | 10/12 | +31.8% | 1.47× | 10 / 0 / 2 |
| fftn | 2/12 | -37.3% | 0.73× | 2 / 0 / 10 |
| ifftn | 2/12 | -31.6% | 0.76× | 2 / 0 / 10 |
| rfftn | 4/12 | -17.0% | 0.85× | 3 / 1 / 8 |
| irfftn | 9/12 | +25.6% | 1.34× | 9 / 0 / 3 |
| hfftn | 9/12 | +28.2% | 1.39× | 9 / 1 / 2 |
| ihfftn | 7/12 | +8.0% | 1.09× | 4 / 3 / 5 |
| stft | 5/8 | +13.0% | 1.15× | 4 / 1 / 3 |
| istft | 8/8 | +53.0% | 2.13× | 8 / 0 / 0 |
| **All cases** | 174/256 | +23.9% | 1.31× | 160 / 26 / 70 |

### Largest relative slowdowns

| Operation | Bits per scalar | Batch | Shape | Parameter | Stock µs | Adapter µs | Time saved |
|---|---:|---:|---|---|---:|---:|---:|
| fftn | 32 | 1 | 15x23x65 | backward | 250.53 | 562.61 | -124.9% |
| ifftn | 64 | 1 | 15x23x65 | backward | 247.26 | 522.56 | -109.8% |
| ifftn | 32 | 1 | 15x23x65 | backward | 268.18 | 558.56 | -109.6% |
| fftn | 64 | 1 | 15x23x65 | backward | 247.99 | 518.35 | -109.3% |
| fftn | 32 | 1 | 32x32x32 | backward | 123.99 | 254.57 | -105.1% |
| ifftn | 32 | 1 | 32x32x32 | backward | 137.18 | 250.65 | -82.2% |
| rfftn | 32 | 1 | 15x23x65 | backward | 162.64 | 271.50 | -67.2% |
| fftn | 32 | 1 | 8x16x32 | backward | 25.80 | 43.32 | -67.1% |
| fftn | 32 | 1 | 13x15x21 | backward | 44.84 | 74.13 | -66.8% |
| rfftn | 32 | 1 | 13x15x21 | backward | 32.58 | 52.77 | -62.3% |

## Output checks

All 856 cases executed at least one native transform. Before timing, compare shapes, dtypes and relative L2 errors, including tuple outputs. The largest relative errors by precision were

- 32-bit scalars 4.43e-07
- 64-bit scalars 9.84e-16
