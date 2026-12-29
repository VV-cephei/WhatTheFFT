# SciPy and PyTorch adapter timings

Each case compares a stock CPU call to the same call with WhatTheFFT enabled. The geometric mean gives each case equal weight. Negative time saved means the adapter took longer. The 5% band counts faster by more than 5%, within 5% and slower by more than 5%.

Additional shapes and explicit normalization, seed `1009100244`.

## Across both adapters

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| scipy | 508/600 | +27.3% | 1.38× | 472 / 65 / 63 |
| torch | 180/256 | +28.3% | 1.40× | 174 / 16 / 66 |
| **All cases** | 688/856 | +27.6% | 1.38× | 646 / 81 / 129 |

## SciPy

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| Complex FFT | 59/80 | +17.5% | 1.21× | 52 / 11 / 17 |
| Real FFT | 62/80 | +21.3% | 1.27× | 55 / 12 / 13 |
| Hermitian FFT | 57/80 | +19.1% | 1.24× | 50 / 14 / 16 |
| Spectral estimates | 30/32 | +12.7% | 1.15× | 21 / 11 / 0 |
| STFT | 13/16 | +15.4% | 1.18× | 12 / 3 / 1 |
| DCT | 117/128 | +30.8% | 1.44× | 115 / 5 / 8 |
| DST | 118/128 | +31.0% | 1.45× | 116 / 6 / 6 |
| Hankel | 16/16 | +78.6% | 4.68× | 16 / 0 / 0 |
| Signal processing | 36/40 | +29.3% | 1.41× | 35 / 3 / 2 |
| **All cases** | 508/600 | +27.3% | 1.38× | 472 / 65 / 63 |

### Individual operations

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| fft | 13/16 | +27.1% | 1.37× | 13 / 0 / 3 |
| ifft | 14/16 | +30.1% | 1.43× | 13 / 1 / 2 |
| rfft | 14/16 | +30.6% | 1.44× | 14 / 1 / 1 |
| irfft | 14/16 | +31.5% | 1.46× | 14 / 1 / 1 |
| hfft | 13/16 | +29.6% | 1.42× | 13 / 2 / 1 |
| ihfft | 13/16 | +28.4% | 1.40× | 12 / 3 / 1 |
| fft2 | 9/12 | +15.0% | 1.18× | 7 / 4 / 1 |
| ifft2 | 10/12 | +15.5% | 1.18× | 7 / 4 / 1 |
| rfft2 | 11/12 | +23.6% | 1.31× | 8 / 3 / 1 |
| irfft2 | 11/12 | +23.9% | 1.31× | 8 / 4 / 0 |
| hfft2 | 10/12 | +22.5% | 1.29× | 8 / 4 / 0 |
| ihfft2 | 9/12 | +19.8% | 1.25× | 7 / 3 / 2 |
| fftn | 6/12 | +1.8% | 1.02× | 6 / 1 / 5 |
| ifftn | 7/12 | +3.6% | 1.04× | 6 / 1 / 5 |
| rfftn | 6/12 | +1.9% | 1.02× | 5 / 1 / 6 |
| irfftn | 6/12 | +4.6% | 1.05× | 6 / 2 / 4 |
| hfftn | 6/12 | +3.8% | 1.04× | 6 / 0 / 6 |
| ihfftn | 6/12 | -2.0% | 0.98× | 4 / 2 / 6 |
| welch | 7/8 | +13.0% | 1.15× | 6 / 2 / 0 |
| csd | 7/8 | +14.9% | 1.18× | 6 / 2 / 0 |
| spectrogram | 8/8 | +13.5% | 1.16× | 4 / 4 / 0 |
| periodogram | 8/8 | +9.2% | 1.10× | 5 / 3 / 0 |
| stft | 5/8 | +17.5% | 1.21× | 5 / 2 / 1 |
| istft | 8/8 | +13.3% | 1.15× | 7 / 1 / 0 |
| dct | 31/32 | +32.2% | 1.47× | 31 / 0 / 1 |
| idct | 31/32 | +32.4% | 1.48× | 31 / 0 / 1 |
| dst | 29/32 | +28.0% | 1.39× | 29 / 0 / 3 |
| idst | 29/32 | +28.4% | 1.40× | 29 / 0 / 3 |
| dctn | 28/32 | +29.1% | 1.41× | 27 / 2 / 3 |
| idctn | 27/32 | +29.3% | 1.41× | 26 / 3 / 3 |
| dstn | 30/32 | +33.6% | 1.51× | 29 / 3 / 0 |
| idstn | 30/32 | +33.5% | 1.50× | 29 / 3 / 0 |
| fht | 8/8 | +79.0% | 4.76× | 8 / 0 / 0 |
| ifht | 8/8 | +78.2% | 4.59× | 8 / 0 / 0 |
| fftconvolve | 8/8 | +34.9% | 1.54× | 8 / 0 / 0 |
| oaconvolve | 7/8 | +14.2% | 1.17× | 6 / 2 / 0 |
| correlate | 8/8 | +34.3% | 1.52× | 8 / 0 / 0 |
| resample | 6/8 | +35.7% | 1.55× | 6 / 0 / 2 |
| hilbert | 7/8 | +25.2% | 1.34× | 7 / 1 / 0 |
| **All cases** | 508/600 | +27.3% | 1.38× | 472 / 65 / 63 |

### Largest relative slowdowns

| Operation | Bits per scalar | Batch | Shape | Parameter | Stock µs | Adapter µs | Time saved |
|---|---:|---:|---|---|---:|---:|---:|
| ihfftn | 32 | 1 | 31x18x60 | ortho | 219.26 | 407.21 | -90.3% |
| rfftn | 32 | 1 | 31x18x60 | ortho | 213.45 | 402.51 | -88.8% |
| hfftn | 32 | 1 | 31x18x60 | ortho | 225.81 | 398.15 | -75.1% |
| idst | 64 | 1 | 1536 | 1 | 31.83 | 55.56 | -74.4% |
| irfftn | 32 | 1 | 31x18x60 | ortho | 222.58 | 389.15 | -74.2% |
| dst | 64 | 1 | 1536 | 1 | 32.75 | 56.16 | -71.6% |
| fftn | 32 | 1 | 31x18x60 | ortho | 408.01 | 678.63 | -67.8% |
| ifftn | 32 | 1 | 31x18x60 | ortho | 404.67 | 675.17 | -66.1% |
| idctn | 32 | 1 | 40x63 | 1 | 37.15 | 56.07 | -53.4% |
| dctn | 32 | 1 | 40x63 | 1 | 37.15 | 55.79 | -50.6% |

## PyTorch CPU

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| Complex FFT | 40/80 | +6.2% | 1.07× | 39 / 3 / 38 |
| Real FFT | 58/80 | +33.0% | 1.49× | 57 / 6 / 17 |
| Hermitian FFT | 68/80 | +39.7% | 1.66× | 65 / 5 / 10 |
| STFT | 14/16 | +37.7% | 1.61× | 13 / 2 / 1 |
| **All cases** | 180/256 | +28.3% | 1.40× | 174 / 16 / 66 |

### Individual operations

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| fft | 14/16 | +32.0% | 1.47× | 14 / 0 / 2 |
| ifft | 14/16 | +32.1% | 1.47× | 14 / 1 / 1 |
| rfft | 14/16 | +54.2% | 2.18× | 14 / 0 / 2 |
| irfft | 14/16 | +54.5% | 2.20× | 14 / 0 / 2 |
| hfft | 15/16 | +58.9% | 2.43× | 14 / 2 / 0 |
| ihfft | 14/16 | +52.8% | 2.12× | 14 / 0 / 2 |
| fft2 | 4/12 | -2.9% | 0.97× | 4 / 0 / 8 |
| ifft2 | 4/12 | -4.2% | 0.96× | 4 / 1 / 7 |
| rfft2 | 7/12 | +7.8% | 1.08× | 7 / 1 / 4 |
| irfft2 | 11/12 | +29.0% | 1.41× | 10 / 2 / 0 |
| hfft2 | 12/12 | +39.3% | 1.65× | 12 / 0 / 0 |
| ihfft2 | 10/12 | +26.7% | 1.36× | 10 / 0 / 2 |
| fftn | 2/12 | -30.9% | 0.76× | 2 / 0 / 10 |
| ifftn | 2/12 | -30.0% | 0.77× | 1 / 1 / 10 |
| rfftn | 2/12 | -5.2% | 0.95× | 2 / 3 / 7 |
| irfftn | 10/12 | +18.4% | 1.23× | 10 / 0 / 2 |
| hfftn | 10/12 | +24.9% | 1.33× | 10 / 0 / 2 |
| ihfftn | 7/12 | +8.7% | 1.10× | 5 / 3 / 4 |
| stft | 6/8 | +26.2% | 1.35× | 5 / 2 / 1 |
| istft | 8/8 | +47.5% | 1.90× | 8 / 0 / 0 |
| **All cases** | 180/256 | +28.3% | 1.40× | 174 / 16 / 66 |

### Largest relative slowdowns

| Operation | Bits per scalar | Batch | Shape | Parameter | Stock µs | Adapter µs | Time saved |
|---|---:|---:|---|---|---:|---:|---:|
| ifftn | 64 | 1 | 31x18x60 | ortho | 308.47 | 540.48 | -79.6% |
| fftn | 64 | 1 | 31x18x60 | ortho | 302.60 | 523.75 | -75.6% |
| fftn | 32 | 1 | 31x18x60 | ortho | 431.62 | 678.19 | -57.8% |
| ifftn | 32 | 1 | 4x35x48 | ortho | 45.45 | 71.20 | -56.4% |
| fftn | 32 | 1 | 4x35x48 | ortho | 46.00 | 72.12 | -56.2% |
| fftn | 64 | 5 | 5x7x13 | ortho | 26.05 | 39.87 | -56.1% |
| ifftn | 32 | 1 | 31x18x60 | ortho | 434.00 | 676.48 | -54.6% |
| ifftn | 64 | 5 | 5x7x13 | ortho | 25.78 | 39.52 | -51.3% |
| rfftn | 32 | 1 | 31x18x60 | ortho | 256.69 | 387.48 | -51.0% |
| ifftn | 64 | 1 | 36x16x40 | ortho | 182.38 | 265.72 | -47.4% |

## Output checks

All 856 cases executed at least one native transform. Before timing, compare shapes, dtypes and relative L2 errors, including tuple outputs. The largest relative errors by precision were

- 32-bit scalars 4.62e-07
- 64-bit scalars 9.84e-16
