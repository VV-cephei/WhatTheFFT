# SciPy and PyTorch adapter timings

Each case compares a stock CPU call to the same call with WhatTheFFT enabled. The geometric mean gives each case equal weight. Negative time saved means the adapter took longer. The 5% band counts faster by more than 5%, within 5% and slower by more than 5%.

Additional shapes and explicit normalization, seed `1009100244`.

## Across both adapters

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| scipy | 499/600 | +27.1% | 1.37× | 457 / 67 / 76 |
| torch | 180/256 | +27.4% | 1.38× | 174 / 16 / 66 |
| **All cases** | 679/856 | +27.2% | 1.37× | 631 / 83 / 142 |

## SciPy

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| Complex FFT | 57/80 | +16.2% | 1.19× | 52 / 9 / 19 |
| Real FFT | 62/80 | +19.6% | 1.24× | 48 / 16 / 16 |
| Hermitian FFT | 57/80 | +17.7% | 1.22× | 49 / 16 / 15 |
| Spectral estimates | 26/32 | +12.0% | 1.14× | 23 / 6 / 3 |
| STFT | 13/16 | +14.5% | 1.17× | 12 / 2 / 2 |
| DCT | 114/128 | +31.4% | 1.46× | 110 / 7 / 11 |
| DST | 118/128 | +32.2% | 1.47× | 112 / 8 / 8 |
| Hankel | 16/16 | +77.9% | 4.52× | 16 / 0 / 0 |
| Signal processing | 36/40 | +29.0% | 1.41× | 35 / 3 / 2 |
| **All cases** | 499/600 | +27.1% | 1.37× | 457 / 67 / 76 |

### Individual operations

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| fft | 13/16 | +26.5% | 1.36× | 13 / 1 / 2 |
| ifft | 13/16 | +30.4% | 1.44× | 13 / 1 / 2 |
| rfft | 14/16 | +30.4% | 1.44× | 12 / 3 / 1 |
| irfft | 14/16 | +30.8% | 1.44× | 13 / 1 / 2 |
| hfft | 13/16 | +28.4% | 1.40× | 13 / 2 / 1 |
| ihfft | 13/16 | +28.6% | 1.40× | 12 / 3 / 1 |
| fft2 | 9/12 | +12.7% | 1.15× | 7 / 3 / 2 |
| ifft2 | 9/12 | +13.0% | 1.15× | 7 / 3 / 2 |
| rfft2 | 11/12 | +20.8% | 1.26× | 7 / 4 / 1 |
| irfft2 | 10/12 | +21.6% | 1.28× | 7 / 4 / 1 |
| hfft2 | 10/12 | +20.0% | 1.25× | 7 / 4 / 1 |
| ihfft2 | 9/12 | +19.7% | 1.25× | 7 / 3 / 2 |
| fftn | 6/12 | -0.2% | 1.00× | 6 / 0 / 6 |
| ifftn | 7/12 | +1.2% | 1.01× | 6 / 1 / 5 |
| rfftn | 6/12 | -1.7% | 0.98× | 4 / 2 / 6 |
| irfftn | 7/12 | +2.1% | 1.02× | 5 / 2 / 5 |
| hfftn | 6/12 | -1.6% | 0.98× | 5 / 2 / 5 |
| ihfftn | 6/12 | -2.3% | 0.98× | 5 / 2 / 5 |
| welch | 6/8 | +12.3% | 1.14× | 6 / 1 / 1 |
| csd | 6/8 | +15.0% | 1.18× | 5 / 2 / 1 |
| spectrogram | 6/8 | +11.4% | 1.13× | 4 / 3 / 1 |
| periodogram | 8/8 | +9.1% | 1.10× | 8 / 0 / 0 |
| stft | 5/8 | +14.5% | 1.17× | 4 / 2 / 2 |
| istft | 8/8 | +14.6% | 1.17× | 8 / 0 / 0 |
| dct | 31/32 | +30.7% | 1.44× | 31 / 0 / 1 |
| idct | 31/32 | +31.8% | 1.47× | 30 / 1 / 1 |
| dst | 29/32 | +27.2% | 1.37× | 28 / 1 / 3 |
| idst | 29/32 | +27.5% | 1.38× | 28 / 1 / 3 |
| dctn | 26/32 | +31.4% | 1.46× | 24 / 3 / 5 |
| idctn | 26/32 | +31.8% | 1.47× | 25 / 3 / 4 |
| dstn | 29/32 | +36.9% | 1.59× | 28 / 3 / 1 |
| idstn | 31/32 | +36.5% | 1.57× | 28 / 3 / 1 |
| fht | 8/8 | +78.1% | 4.57× | 8 / 0 / 0 |
| ifht | 8/8 | +77.7% | 4.47× | 8 / 0 / 0 |
| fftconvolve | 8/8 | +34.8% | 1.53× | 8 / 0 / 0 |
| oaconvolve | 7/8 | +14.5% | 1.17× | 6 / 2 / 0 |
| correlate | 8/8 | +34.0% | 1.51× | 8 / 0 / 0 |
| resample | 6/8 | +34.2% | 1.52× | 6 / 0 / 2 |
| hilbert | 7/8 | +25.5% | 1.34× | 7 / 1 / 0 |
| **All cases** | 499/600 | +27.1% | 1.37× | 457 / 67 / 76 |

### Largest relative slowdowns

| Operation | Bits per scalar | Batch | Shape | Parameter | Stock µs | Adapter µs | Time saved |
|---|---:|---:|---|---|---:|---:|---:|
| rfftn | 32 | 1 | 31x18x60 | ortho | 214.70 | 408.69 | -90.8% |
| ihfftn | 32 | 1 | 31x18x60 | ortho | 221.43 | 410.03 | -87.1% |
| hfftn | 32 | 1 | 31x18x60 | ortho | 225.42 | 434.24 | -84.4% |
| irfftn | 32 | 1 | 31x18x60 | ortho | 229.97 | 422.36 | -83.8% |
| idst | 64 | 1 | 1536 | 1 | 32.84 | 59.02 | -80.8% |
| dst | 64 | 1 | 1536 | 1 | 33.39 | 58.50 | -78.3% |
| fftn | 32 | 1 | 31x18x60 | ortho | 407.28 | 718.33 | -77.2% |
| ifftn | 32 | 1 | 31x18x60 | ortho | 413.38 | 721.09 | -76.7% |
| idctn | 32 | 1 | 40x63 | 1 | 37.46 | 57.40 | -53.7% |
| dctn | 32 | 1 | 40x63 | 1 | 35.70 | 54.77 | -53.5% |

## PyTorch CPU

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| Complex FFT | 40/80 | +5.3% | 1.06× | 40 / 3 / 37 |
| Real FFT | 59/80 | +31.9% | 1.47× | 56 / 7 / 17 |
| Hermitian FFT | 67/80 | +39.0% | 1.64× | 64 / 5 / 11 |
| STFT | 14/16 | +37.7% | 1.61× | 14 / 1 / 1 |
| **All cases** | 180/256 | +27.4% | 1.38× | 174 / 16 / 66 |

### Individual operations

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| fft | 14/16 | +30.5% | 1.44× | 14 / 0 / 2 |
| ifft | 14/16 | +31.6% | 1.46× | 14 / 1 / 1 |
| rfft | 14/16 | +53.5% | 2.15× | 14 / 0 / 2 |
| irfft | 14/16 | +53.8% | 2.16× | 14 / 0 / 2 |
| hfft | 15/16 | +58.8% | 2.42× | 14 / 1 / 1 |
| ihfft | 14/16 | +52.7% | 2.12× | 14 / 0 / 2 |
| fft2 | 4/12 | -2.7% | 0.97× | 4 / 1 / 7 |
| ifft2 | 4/12 | -3.9% | 0.96× | 4 / 1 / 7 |
| rfft2 | 7/12 | +7.1% | 1.08× | 6 / 2 / 4 |
| irfft2 | 11/12 | +28.3% | 1.39× | 10 / 2 / 0 |
| hfft2 | 12/12 | +38.0% | 1.61× | 12 / 0 / 0 |
| ihfft2 | 10/12 | +25.5% | 1.34× | 9 / 1 / 2 |
| fftn | 2/12 | -33.5% | 0.75× | 2 / 0 / 10 |
| ifftn | 2/12 | -32.0% | 0.76× | 2 / 0 / 10 |
| rfftn | 3/12 | -8.1% | 0.92× | 2 / 3 / 7 |
| irfftn | 10/12 | +16.5% | 1.20× | 10 / 0 / 2 |
| hfftn | 10/12 | +23.0% | 1.30× | 10 / 0 / 2 |
| ihfftn | 6/12 | +7.5% | 1.08× | 5 / 3 / 4 |
| stft | 6/8 | +26.2% | 1.35× | 6 / 1 / 1 |
| istft | 8/8 | +47.5% | 1.90× | 8 / 0 / 0 |
| **All cases** | 180/256 | +27.4% | 1.38× | 174 / 16 / 66 |

### Largest relative slowdowns

| Operation | Bits per scalar | Batch | Shape | Parameter | Stock µs | Adapter µs | Time saved |
|---|---:|---:|---|---|---:|---:|---:|
| ifftn | 64 | 1 | 31x18x60 | ortho | 331.49 | 565.50 | -72.5% |
| fftn | 32 | 1 | 31x18x60 | ortho | 430.00 | 714.29 | -66.9% |
| fftn | 64 | 1 | 31x18x60 | ortho | 360.63 | 566.80 | -64.3% |
| ifftn | 32 | 1 | 31x18x60 | ortho | 455.79 | 734.27 | -61.9% |
| ifftn | 32 | 1 | 4x35x48 | ortho | 46.95 | 76.26 | -61.0% |
| fftn | 32 | 1 | 4x35x48 | ortho | 46.76 | 73.94 | -60.2% |
| rfftn | 32 | 1 | 31x18x60 | ortho | 264.29 | 419.68 | -57.1% |
| fftn | 64 | 5 | 5x7x13 | ortho | 26.11 | 39.42 | -53.8% |
| ifftn | 64 | 1 | 36x16x40 | ortho | 176.29 | 265.71 | -52.6% |
| ifftn | 64 | 5 | 5x7x13 | ortho | 26.04 | 39.48 | -51.9% |

## Output checks

All 856 cases executed at least one native transform. Before timing, compare shapes, dtypes and relative L2 errors, including tuple outputs. The largest relative errors by precision were

- 32-bit scalars 4.62e-07
- 64-bit scalars 9.84e-16
