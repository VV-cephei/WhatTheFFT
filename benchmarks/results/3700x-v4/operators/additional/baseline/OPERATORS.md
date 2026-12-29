# SciPy and PyTorch adapter timings

Each case compares a stock CPU call to the same call with WhatTheFFT enabled. The geometric mean gives each case equal weight. Negative time saved means the adapter took longer. The 5% band counts faster by more than 5%, within 5% and slower by more than 5%.

Additional shapes and explicit normalization, seed `1009100244`.

## Across both adapters

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| scipy | 598/600 | +49.6% | 1.99× | 598 / 0 / 2 |
| torch | 255/256 | +61.4% | 2.59× | 253 / 3 / 0 |
| **All cases** | 853/856 | +53.5% | 2.15× | 851 / 3 / 2 |

## SciPy

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| Complex FFT | 80/80 | +54.0% | 2.18× | 80 / 0 / 0 |
| Real FFT | 80/80 | +55.3% | 2.24× | 80 / 0 / 0 |
| Hermitian FFT | 80/80 | +52.6% | 2.11× | 80 / 0 / 0 |
| Spectral estimates | 32/32 | +30.5% | 1.44× | 32 / 0 / 0 |
| STFT | 16/16 | +38.4% | 1.62× | 16 / 0 / 0 |
| DCT | 126/128 | +42.6% | 1.74× | 126 / 0 / 2 |
| DST | 128/128 | +44.3% | 1.79× | 128 / 0 / 0 |
| Hankel | 16/16 | +84.2% | 6.32× | 16 / 0 / 0 |
| Signal processing | 40/40 | +52.9% | 2.12× | 40 / 0 / 0 |
| **All cases** | 598/600 | +49.6% | 1.99× | 598 / 0 / 2 |

### Individual operations

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| fft | 16/16 | +58.9% | 2.43× | 16 / 0 / 0 |
| ifft | 16/16 | +59.8% | 2.49× | 16 / 0 / 0 |
| rfft | 16/16 | +56.6% | 2.31× | 16 / 0 / 0 |
| irfft | 16/16 | +58.0% | 2.38× | 16 / 0 / 0 |
| hfft | 16/16 | +55.6% | 2.25× | 16 / 0 / 0 |
| ihfft | 16/16 | +54.0% | 2.18× | 16 / 0 / 0 |
| fft2 | 12/12 | +48.7% | 1.95× | 12 / 0 / 0 |
| ifft2 | 12/12 | +49.8% | 1.99× | 12 / 0 / 0 |
| rfft2 | 12/12 | +53.9% | 2.17× | 12 / 0 / 0 |
| irfft2 | 12/12 | +54.8% | 2.21× | 12 / 0 / 0 |
| hfft2 | 12/12 | +52.4% | 2.10× | 12 / 0 / 0 |
| ihfft2 | 12/12 | +50.9% | 2.04× | 12 / 0 / 0 |
| fftn | 12/12 | +50.6% | 2.02× | 12 / 0 / 0 |
| ifftn | 12/12 | +51.3% | 2.05× | 12 / 0 / 0 |
| rfftn | 12/12 | +52.5% | 2.11× | 12 / 0 / 0 |
| irfftn | 12/12 | +54.7% | 2.21× | 12 / 0 / 0 |
| hfftn | 12/12 | +51.3% | 2.06× | 12 / 0 / 0 |
| ihfftn | 12/12 | +49.9% | 2.00× | 12 / 0 / 0 |
| welch | 8/8 | +34.9% | 1.54× | 8 / 0 / 0 |
| csd | 8/8 | +35.8% | 1.56× | 8 / 0 / 0 |
| spectrogram | 8/8 | +36.5% | 1.58× | 8 / 0 / 0 |
| periodogram | 8/8 | +11.8% | 1.13× | 8 / 0 / 0 |
| stft | 8/8 | +46.0% | 1.85× | 8 / 0 / 0 |
| istft | 8/8 | +29.7% | 1.42× | 8 / 0 / 0 |
| dct | 32/32 | +43.1% | 1.76× | 32 / 0 / 0 |
| idct | 32/32 | +43.4% | 1.77× | 32 / 0 / 0 |
| dst | 32/32 | +43.3% | 1.76× | 32 / 0 / 0 |
| idst | 32/32 | +44.1% | 1.79× | 32 / 0 / 0 |
| dctn | 31/32 | +42.0% | 1.72× | 31 / 0 / 1 |
| idctn | 31/32 | +42.0% | 1.72× | 31 / 0 / 1 |
| dstn | 32/32 | +44.6% | 1.80× | 32 / 0 / 0 |
| idstn | 32/32 | +45.2% | 1.82× | 32 / 0 / 0 |
| fht | 8/8 | +84.6% | 6.48× | 8 / 0 / 0 |
| ifht | 8/8 | +83.8% | 6.16× | 8 / 0 / 0 |
| fftconvolve | 8/8 | +56.3% | 2.29× | 8 / 0 / 0 |
| oaconvolve | 8/8 | +40.2% | 1.67× | 8 / 0 / 0 |
| correlate | 8/8 | +54.9% | 2.22× | 8 / 0 / 0 |
| resample | 8/8 | +60.4% | 2.53× | 8 / 0 / 0 |
| hilbert | 8/8 | +50.4% | 2.01× | 8 / 0 / 0 |
| **All cases** | 598/600 | +49.6% | 1.99× | 598 / 0 / 2 |

### Largest relative slowdowns

| Operation | Bits per scalar | Batch | Shape | Parameter | Stock µs | Adapter µs | Time saved |
|---|---:|---:|---|---|---:|---:|---:|
| idctn | 32 | 1 | 40x63 | 1 | 37.22 | 43.05 | -15.5% |
| dctn | 32 | 1 | 40x63 | 1 | 36.51 | 42.37 | -15.2% |

## PyTorch CPU

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| Complex FFT | 79/80 | +50.0% | 2.00× | 77 / 3 / 0 |
| Real FFT | 80/80 | +63.8% | 2.76× | 80 / 0 / 0 |
| Hermitian FFT | 80/80 | +66.6% | 2.99× | 80 / 0 / 0 |
| STFT | 16/16 | +69.7% | 3.30× | 16 / 0 / 0 |
| **All cases** | 255/256 | +61.4% | 2.59× | 253 / 3 / 0 |

### Individual operations

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| fft | 16/16 | +62.8% | 2.69× | 16 / 0 / 0 |
| ifft | 16/16 | +63.1% | 2.71× | 16 / 0 / 0 |
| rfft | 16/16 | +72.9% | 3.69× | 16 / 0 / 0 |
| irfft | 16/16 | +72.7% | 3.66× | 16 / 0 / 0 |
| hfft | 16/16 | +75.0% | 4.01× | 16 / 0 / 0 |
| ihfft | 16/16 | +71.1% | 3.46× | 16 / 0 / 0 |
| fft2 | 12/12 | +41.8% | 1.72× | 12 / 0 / 0 |
| ifft2 | 12/12 | +41.4% | 1.71× | 11 / 1 / 0 |
| rfft2 | 12/12 | +47.5% | 1.90× | 12 / 0 / 0 |
| irfft2 | 12/12 | +59.9% | 2.49× | 12 / 0 / 0 |
| hfft2 | 12/12 | +65.1% | 2.86× | 12 / 0 / 0 |
| ihfft2 | 12/12 | +57.6% | 2.36× | 12 / 0 / 0 |
| fftn | 11/12 | +36.4% | 1.57× | 11 / 1 / 0 |
| ifftn | 12/12 | +36.1% | 1.56× | 11 / 1 / 0 |
| rfftn | 12/12 | +52.6% | 2.11× | 12 / 0 / 0 |
| irfftn | 12/12 | +63.0% | 2.70× | 12 / 0 / 0 |
| hfftn | 12/12 | +65.1% | 2.87× | 12 / 0 / 0 |
| ihfftn | 12/12 | +56.9% | 2.32× | 12 / 0 / 0 |
| stft | 8/8 | +63.6% | 2.75× | 8 / 0 / 0 |
| istft | 8/8 | +74.7% | 3.95× | 8 / 0 / 0 |
| **All cases** | 255/256 | +61.4% | 2.59× | 253 / 3 / 0 |

### Largest relative slowdowns

| Operation | Bits per scalar | Batch | Shape | Parameter | Stock µs | Adapter µs | Time saved |
|---|---:|---:|---|---|---:|---:|---:|
| fftn | 64 | 5 | 5x7x13 | ortho | 31.62 | 31.84 | -1.9% |

## Output checks

All 856 cases executed at least one native transform. Before timing, compare shapes, dtypes and relative L2 errors, including tuple outputs. The largest relative errors by precision were

- 32-bit scalars 4.6e-07
- 64-bit scalars 9.6e-16
