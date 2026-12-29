# SciPy and PyTorch adapter timings

Each case compares a stock CPU call to the same call with WhatTheFFT enabled. The geometric mean gives each case equal weight. Negative time saved means the adapter took longer. The 5% band counts faster by more than 5%, within 5% and slower by more than 5%.

## Across both adapters

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| scipy | 600/600 | +50.4% | 2.02× | 595 / 5 / 0 |
| torch | 256/256 | +58.6% | 2.41× | 253 / 3 / 0 |
| **All cases** | 856/856 | +53.0% | 2.13× | 848 / 8 / 0 |

## SciPy

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| Complex FFT | 80/80 | +56.3% | 2.29× | 79 / 1 / 0 |
| Real FFT | 80/80 | +56.6% | 2.30× | 80 / 0 / 0 |
| Hermitian FFT | 80/80 | +53.9% | 2.17× | 80 / 0 / 0 |
| Spectral estimates | 32/32 | +33.2% | 1.50× | 28 / 4 / 0 |
| STFT | 16/16 | +38.6% | 1.63× | 16 / 0 / 0 |
| DCT | 128/128 | +43.4% | 1.77× | 128 / 0 / 0 |
| DST | 128/128 | +43.3% | 1.76× | 128 / 0 / 0 |
| Hankel | 16/16 | +82.8% | 5.81× | 16 / 0 / 0 |
| Signal processing | 40/40 | +54.2% | 2.19× | 40 / 0 / 0 |
| **All cases** | 600/600 | +50.4% | 2.02× | 595 / 5 / 0 |

### Individual operations

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| fft | 16/16 | +59.9% | 2.49× | 16 / 0 / 0 |
| ifft | 16/16 | +61.1% | 2.57× | 16 / 0 / 0 |
| rfft | 16/16 | +55.8% | 2.26× | 16 / 0 / 0 |
| irfft | 16/16 | +58.7% | 2.42× | 16 / 0 / 0 |
| hfft | 16/16 | +54.7% | 2.21× | 16 / 0 / 0 |
| ihfft | 16/16 | +55.2% | 2.23× | 16 / 0 / 0 |
| fft2 | 12/12 | +58.3% | 2.40× | 12 / 0 / 0 |
| ifft2 | 12/12 | +59.1% | 2.45× | 12 / 0 / 0 |
| rfft2 | 12/12 | +61.3% | 2.58× | 12 / 0 / 0 |
| irfft2 | 12/12 | +62.2% | 2.64× | 12 / 0 / 0 |
| hfft2 | 12/12 | +58.6% | 2.41× | 12 / 0 / 0 |
| ihfft2 | 12/12 | +59.0% | 2.44× | 12 / 0 / 0 |
| fftn | 12/12 | +47.0% | 1.89× | 11 / 1 / 0 |
| ifftn | 12/12 | +47.5% | 1.91× | 12 / 0 / 0 |
| rfftn | 12/12 | +49.5% | 1.98× | 12 / 0 / 0 |
| irfftn | 12/12 | +49.8% | 1.99× | 12 / 0 / 0 |
| hfftn | 12/12 | +46.4% | 1.86× | 12 / 0 / 0 |
| ihfftn | 12/12 | +47.4% | 1.90× | 12 / 0 / 0 |
| welch | 8/8 | +36.3% | 1.57× | 8 / 0 / 0 |
| csd | 8/8 | +41.2% | 1.70× | 8 / 0 / 0 |
| spectrogram | 8/8 | +37.6% | 1.60× | 8 / 0 / 0 |
| periodogram | 8/8 | +15.0% | 1.18× | 4 / 4 / 0 |
| stft | 8/8 | +44.2% | 1.79× | 8 / 0 / 0 |
| istft | 8/8 | +32.4% | 1.48× | 8 / 0 / 0 |
| dct | 32/32 | +44.6% | 1.81× | 32 / 0 / 0 |
| idct | 32/32 | +44.1% | 1.79× | 32 / 0 / 0 |
| dst | 32/32 | +43.6% | 1.77× | 32 / 0 / 0 |
| idst | 32/32 | +43.8% | 1.78× | 32 / 0 / 0 |
| dctn | 32/32 | +42.1% | 1.73× | 32 / 0 / 0 |
| idctn | 32/32 | +42.6% | 1.74× | 32 / 0 / 0 |
| dstn | 32/32 | +42.6% | 1.74× | 32 / 0 / 0 |
| idstn | 32/32 | +43.3% | 1.76× | 32 / 0 / 0 |
| fht | 8/8 | +83.1% | 5.93× | 8 / 0 / 0 |
| ifht | 8/8 | +82.4% | 5.69× | 8 / 0 / 0 |
| fftconvolve | 8/8 | +58.3% | 2.40× | 8 / 0 / 0 |
| oaconvolve | 8/8 | +42.3% | 1.73× | 8 / 0 / 0 |
| correlate | 8/8 | +55.2% | 2.23× | 8 / 0 / 0 |
| resample | 8/8 | +58.9% | 2.43× | 8 / 0 / 0 |
| hilbert | 8/8 | +54.7% | 2.21× | 8 / 0 / 0 |
| **All cases** | 600/600 | +50.4% | 2.02× | 595 / 5 / 0 |

No slower median ratios in this group.

## PyTorch CPU

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| Complex FFT | 80/80 | +50.0% | 2.00× | 77 / 3 / 0 |
| Real FFT | 80/80 | +60.2% | 2.51× | 80 / 0 / 0 |
| Hermitian FFT | 80/80 | +63.2% | 2.72× | 80 / 0 / 0 |
| STFT | 16/16 | +64.1% | 2.79× | 16 / 0 / 0 |
| **All cases** | 256/256 | +58.6% | 2.41× | 253 / 3 / 0 |

### Individual operations

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| fft | 16/16 | +59.1% | 2.45× | 16 / 0 / 0 |
| ifft | 16/16 | +59.1% | 2.45× | 16 / 0 / 0 |
| rfft | 16/16 | +63.9% | 2.77× | 16 / 0 / 0 |
| irfft | 16/16 | +65.9% | 2.93× | 16 / 0 / 0 |
| hfft | 16/16 | +67.9% | 3.11× | 16 / 0 / 0 |
| ihfft | 16/16 | +62.9% | 2.70× | 16 / 0 / 0 |
| fft2 | 12/12 | +49.3% | 1.97× | 12 / 0 / 0 |
| ifft2 | 12/12 | +50.7% | 2.03× | 12 / 0 / 0 |
| rfft2 | 12/12 | +52.1% | 2.09× | 12 / 0 / 0 |
| irfft2 | 12/12 | +66.3% | 2.97× | 12 / 0 / 0 |
| hfft2 | 12/12 | +67.8% | 3.10× | 12 / 0 / 0 |
| ihfft2 | 12/12 | +61.9% | 2.62× | 12 / 0 / 0 |
| fftn | 12/12 | +33.4% | 1.50× | 10 / 2 / 0 |
| ifftn | 12/12 | +35.7% | 1.55× | 11 / 1 / 0 |
| rfftn | 12/12 | +42.3% | 1.73× | 12 / 0 / 0 |
| irfftn | 12/12 | +61.9% | 2.63× | 12 / 0 / 0 |
| hfftn | 12/12 | +62.7% | 2.68× | 12 / 0 / 0 |
| ihfftn | 12/12 | +52.6% | 2.11× | 12 / 0 / 0 |
| stft | 8/8 | +52.1% | 2.09× | 8 / 0 / 0 |
| istft | 8/8 | +73.1% | 3.72× | 8 / 0 / 0 |
| **All cases** | 256/256 | +58.6% | 2.41× | 253 / 3 / 0 |

No slower median ratios in this group.

## Output checks

All 856 cases executed at least one native transform. Before timing, compare shapes, dtypes and relative L2 errors, including tuple outputs. The largest relative errors by precision were

- 32-bit scalars 3.95e-07
- 64-bit scalars 1.02e-15
