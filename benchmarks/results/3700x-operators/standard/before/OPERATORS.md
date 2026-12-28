# SciPy and PyTorch adapter timings

Each case compares a stock CPU call to the same call with WhatTheFFT enabled. The geometric mean gives each case equal weight. Negative time saved means the adapter took longer. The 5% band counts faster by more than 5%, within 5% and slower by more than 5%.

## Across both adapters

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| scipy | 373/600 | +18.0% | 1.22× | 351 / 35 / 214 |
| torch | 163/256 | +25.4% | 1.34× | 155 / 15 / 86 |
| **All cases** | 536/856 | +20.3% | 1.25× | 506 / 50 / 300 |

## SciPy

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| Complex FFT | 72/80 | +45.4% | 1.83× | 67 / 8 / 5 |
| Real FFT | 76/80 | +43.4% | 1.77× | 73 / 4 / 3 |
| Hermitian FFT | 75/80 | +40.2% | 1.67× | 72 / 5 / 3 |
| Spectral estimates | 29/32 | +32.0% | 1.47× | 27 / 3 / 2 |
| STFT | 16/16 | +38.7% | 1.63× | 16 / 0 / 0 |
| DCT | 29/128 | -40.2% | 0.71× | 26 / 4 / 98 |
| DST | 26/128 | -43.0% | 0.70× | 22 / 5 / 101 |
| Hankel | 16/16 | +82.6% | 5.74× | 16 / 0 / 0 |
| Signal processing | 34/40 | +46.6% | 1.87× | 32 / 6 / 2 |
| **All cases** | 373/600 | +18.0% | 1.22× | 351 / 35 / 214 |

### Individual operations

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| fft | 16/16 | +53.8% | 2.17× | 15 / 1 / 0 |
| ifft | 16/16 | +54.6% | 2.20× | 16 / 0 / 0 |
| rfft | 16/16 | +49.6% | 1.99× | 16 / 0 / 0 |
| irfft | 16/16 | +51.8% | 2.07× | 16 / 0 / 0 |
| hfft | 16/16 | +47.6% | 1.91× | 16 / 0 / 0 |
| ihfft | 16/16 | +47.6% | 1.91× | 16 / 0 / 0 |
| fft2 | 10/12 | +42.2% | 1.73× | 10 / 0 / 2 |
| ifft2 | 10/12 | +42.7% | 1.75× | 10 / 0 / 2 |
| rfft2 | 10/12 | +40.9% | 1.69× | 10 / 1 / 1 |
| irfft2 | 12/12 | +44.1% | 1.79× | 11 / 1 / 0 |
| hfft2 | 11/12 | +39.5% | 1.65× | 10 / 2 / 0 |
| ihfft2 | 10/12 | +37.9% | 1.61× | 10 / 0 / 2 |
| fftn | 10/12 | +34.7% | 1.53× | 8 / 3 / 1 |
| ifftn | 10/12 | +34.5% | 1.53× | 8 / 4 / 0 |
| rfftn | 10/12 | +30.3% | 1.43× | 8 / 2 / 2 |
| irfftn | 12/12 | +35.3% | 1.55× | 12 / 0 / 0 |
| hfftn | 12/12 | +31.1% | 1.45× | 10 / 2 / 0 |
| ihfftn | 10/12 | +29.6% | 1.42× | 10 / 1 / 1 |
| welch | 8/8 | +36.1% | 1.57× | 8 / 0 / 0 |
| csd | 8/8 | +40.3% | 1.67× | 8 / 0 / 0 |
| spectrogram | 8/8 | +37.7% | 1.61× | 8 / 0 / 0 |
| periodogram | 5/8 | +9.9% | 1.11× | 3 / 3 / 2 |
| stft | 8/8 | +43.5% | 1.77× | 8 / 0 / 0 |
| istft | 8/8 | +33.4% | 1.50× | 8 / 0 / 0 |
| dct | 13/32 | -7.8% | 0.93× | 12 / 2 / 18 |
| idct | 14/32 | -6.9% | 0.94× | 12 / 2 / 18 |
| dst | 12/32 | -12.3% | 0.89× | 10 / 3 / 19 |
| idst | 12/32 | -13.5% | 0.88× | 10 / 2 / 20 |
| dctn | 1/32 | -83.5% | 0.54× | 1 / 0 / 31 |
| idctn | 1/32 | -82.8% | 0.55× | 1 / 0 / 31 |
| dstn | 1/32 | -81.4% | 0.55× | 1 / 0 / 31 |
| idstn | 1/32 | -81.0% | 0.55× | 1 / 0 / 31 |
| fht | 8/8 | +83.1% | 5.91× | 8 / 0 / 0 |
| ifht | 8/8 | +82.1% | 5.58× | 8 / 0 / 0 |
| fftconvolve | 6/8 | +49.9% | 2.00× | 6 / 2 / 0 |
| oaconvolve | 7/8 | +32.1% | 1.47× | 6 / 2 / 0 |
| correlate | 7/8 | +48.6% | 1.94× | 6 / 2 / 0 |
| resample | 8/8 | +54.5% | 2.20× | 8 / 0 / 0 |
| hilbert | 6/8 | +45.5% | 1.83× | 6 / 0 / 2 |
| **All cases** | 373/600 | +18.0% | 1.22× | 351 / 35 / 214 |

### Largest relative slowdowns

| Operation | Bits per scalar | Batch | Shape | Parameter | Stock µs | Adapter µs | Time saved |
|---|---:|---:|---|---|---:|---:|---:|
| idstn | 32 | 16 | 8x8 | 1 | 19.40 | 45.92 | -143.3% |
| dstn | 32 | 1 | 8x8 | 1 | 11.67 | 27.93 | -139.4% |
| idctn | 32 | 1 | 8x8 | 4 | 11.39 | 27.02 | -139.1% |
| idctn | 32 | 1 | 8x8 | 2 | 11.56 | 27.33 | -137.9% |
| dstn | 32 | 1 | 8x8 | 2 | 12.05 | 28.34 | -136.7% |
| idctn | 32 | 1 | 8x8 | 3 | 11.49 | 27.08 | -136.0% |
| dstn | 32 | 16 | 8x8 | 2 | 17.12 | 39.52 | -135.0% |
| idctn | 32 | 16 | 8x8 | 3 | 16.87 | 39.57 | -134.7% |
| dctn | 32 | 16 | 8x8 | 2 | 17.14 | 39.24 | -134.3% |
| idstn | 32 | 1 | 8x8 | 1 | 12.68 | 29.44 | -134.2% |

## PyTorch CPU

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| Complex FFT | 44/80 | +12.9% | 1.15× | 43 / 5 / 32 |
| Real FFT | 49/80 | +25.6% | 1.34× | 46 / 4 / 30 |
| Hermitian FFT | 56/80 | +32.6% | 1.48× | 52 / 6 / 22 |
| STFT | 14/16 | +42.0% | 1.72× | 14 / 0 / 2 |
| **All cases** | 163/256 | +25.4% | 1.34× | 155 / 15 / 86 |

### Individual operations

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| fft | 11/16 | +39.4% | 1.65× | 11 / 0 / 5 |
| ifft | 11/16 | +40.3% | 1.68× | 11 / 2 / 3 |
| rfft | 11/16 | +46.3% | 1.86× | 11 / 1 / 4 |
| irfft | 12/16 | +47.2% | 1.89× | 11 / 1 / 4 |
| hfft | 13/16 | +52.4% | 2.10× | 13 / 1 / 2 |
| ihfft | 12/16 | +45.0% | 1.82× | 12 / 0 / 4 |
| fft2 | 5/12 | -6.2% | 0.94× | 5 / 1 / 6 |
| ifft2 | 5/12 | -1.8% | 0.98× | 5 / 1 / 6 |
| rfft2 | 6/12 | -14.0% | 0.88× | 6 / 0 / 6 |
| irfft2 | 6/12 | +23.8% | 1.31× | 6 / 0 / 6 |
| hfft2 | 9/12 | +27.4% | 1.38× | 7 / 2 / 3 |
| ihfft2 | 6/12 | +12.9% | 1.15× | 6 / 0 / 6 |
| fftn | 6/12 | -21.1% | 0.83× | 5 / 1 / 6 |
| ifftn | 6/12 | -18.0% | 0.85× | 6 / 0 / 6 |
| rfftn | 4/12 | -16.0% | 0.86× | 4 / 0 / 8 |
| irfftn | 10/12 | +25.6% | 1.34× | 8 / 2 / 2 |
| hfftn | 10/12 | +27.4% | 1.38× | 9 / 1 / 2 |
| ihfftn | 6/12 | +6.0% | 1.06× | 5 / 2 / 5 |
| stft | 8/8 | +52.5% | 2.11× | 8 / 0 / 0 |
| istft | 6/8 | +29.2% | 1.41× | 6 / 0 / 2 |
| **All cases** | 163/256 | +25.4% | 1.34× | 155 / 15 / 86 |

### Largest relative slowdowns

| Operation | Bits per scalar | Batch | Shape | Parameter | Stock µs | Adapter µs | Time saved |
|---|---:|---:|---|---|---:|---:|---:|
| rfft2 | 64 | 1 | 8x8 | backward | 5.91 | 19.32 | -231.5% |
| rfft2 | 32 | 1 | 8x8 | backward | 6.25 | 19.74 | -214.7% |
| fft2 | 32 | 1 | 8x8 | backward | 6.39 | 18.48 | -195.2% |
| fft2 | 64 | 1 | 8x8 | backward | 6.41 | 18.22 | -194.4% |
| ifft2 | 32 | 1 | 8x8 | backward | 6.44 | 18.52 | -187.6% |
| fftn | 32 | 1 | 4x4x4 | backward | 6.95 | 20.11 | -185.5% |
| ifft2 | 64 | 1 | 8x8 | backward | 6.45 | 17.73 | -174.1% |
| ifftn | 32 | 1 | 4x4x4 | backward | 7.10 | 18.97 | -171.5% |
| rfftn | 32 | 1 | 4x4x4 | backward | 7.78 | 20.41 | -162.2% |
| rfftn | 64 | 1 | 4x4x4 | backward | 7.63 | 19.57 | -158.0% |

## Output checks

All 856 cases executed at least one native transform. Before timing, compare shapes, dtypes and relative L2 errors, including tuple outputs. The largest relative errors by precision were

- 32-bit scalars 3.95e-07
- 64-bit scalars 1.02e-15
