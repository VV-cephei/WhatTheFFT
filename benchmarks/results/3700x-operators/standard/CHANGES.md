# SciPy and PyTorch adapter timings

Each case compares a stock CPU call to the same call with WhatTheFFT enabled. The geometric mean gives each case equal weight. Negative time saved means the adapter took longer. The 5% band counts faster by more than 5%, within 5% and slower by more than 5%.

## Change from the previous build

Each build is compared to its own stock measurements. The last column gives the relative reduction in the adapter-to-stock ratio.

| Scope | Previous wins | Current wins | Previous time saved | Current time saved | Reduction |
|---|---:|---:|---:|---:|---:|
| SciPy | 373/600 | 600/600 | +18.0% | +51.4% | +40.7% |
| SciPy Complex FFT | 72/80 | 80/80 | +45.4% | +56.6% | +20.5% |
| SciPy Real FFT | 76/80 | 80/80 | +43.4% | +57.0% | +24.1% |
| SciPy Hermitian FFT | 75/80 | 80/80 | +40.2% | +54.6% | +24.1% |
| SciPy Spectral estimates | 29/32 | 32/32 | +32.0% | +34.2% | +3.3% |
| SciPy STFT | 16/16 | 16/16 | +38.7% | +40.7% | +3.3% |
| SciPy DCT | 29/128 | 128/128 | -40.2% | +45.0% | +60.8% |
| SciPy DST | 26/128 | 128/128 | -43.0% | +45.2% | +61.7% |
| SciPy Hankel | 16/16 | 16/16 | +82.6% | +82.8% | +1.5% |
| SciPy Signal processing | 34/40 | 40/40 | +46.6% | +54.3% | +14.4% |
| PyTorch CPU | 163/256 | 256/256 | +25.4% | +58.9% | +45.0% |
| PyTorch CPU Complex FFT | 44/80 | 80/80 | +12.9% | +50.1% | +42.8% |
| PyTorch CPU Real FFT | 49/80 | 80/80 | +25.6% | +60.6% | +47.0% |
| PyTorch CPU Hermitian FFT | 56/80 | 80/80 | +32.6% | +63.8% | +46.3% |
| PyTorch CPU STFT | 14/16 | 16/16 | +42.0% | +64.4% | +38.5% |
| **All cases** | 536/856 | 856/856 | +20.3% | +53.8% | +42.0% |

## Across both adapters

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| scipy | 600/600 | +51.4% | 2.06× | 596 / 4 / 0 |
| torch | 256/256 | +58.9% | 2.44× | 254 / 2 / 0 |
| **All cases** | 856/856 | +53.8% | 2.16× | 850 / 6 / 0 |

## SciPy

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| Complex FFT | 80/80 | +56.6% | 2.30× | 79 / 1 / 0 |
| Real FFT | 80/80 | +57.0% | 2.33× | 80 / 0 / 0 |
| Hermitian FFT | 80/80 | +54.6% | 2.20× | 80 / 0 / 0 |
| Spectral estimates | 32/32 | +34.2% | 1.52× | 29 / 3 / 0 |
| STFT | 16/16 | +40.7% | 1.69× | 16 / 0 / 0 |
| DCT | 128/128 | +45.0% | 1.82× | 128 / 0 / 0 |
| DST | 128/128 | +45.2% | 1.82× | 128 / 0 / 0 |
| Hankel | 16/16 | +82.8% | 5.83× | 16 / 0 / 0 |
| Signal processing | 40/40 | +54.3% | 2.19× | 40 / 0 / 0 |
| **All cases** | 600/600 | +51.4% | 2.06× | 596 / 4 / 0 |

### Individual operations

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| fft | 16/16 | +60.2% | 2.51× | 16 / 0 / 0 |
| ifft | 16/16 | +60.3% | 2.52× | 16 / 0 / 0 |
| rfft | 16/16 | +57.1% | 2.33× | 16 / 0 / 0 |
| irfft | 16/16 | +58.6% | 2.42× | 16 / 0 / 0 |
| hfft | 16/16 | +55.3% | 2.24× | 16 / 0 / 0 |
| ihfft | 16/16 | +55.8% | 2.26× | 16 / 0 / 0 |
| fft2 | 12/12 | +59.3% | 2.46× | 12 / 0 / 0 |
| ifft2 | 12/12 | +59.4% | 2.46× | 12 / 0 / 0 |
| rfft2 | 12/12 | +62.0% | 2.63× | 12 / 0 / 0 |
| irfft2 | 12/12 | +62.5% | 2.67× | 12 / 0 / 0 |
| hfft2 | 12/12 | +59.2% | 2.45× | 12 / 0 / 0 |
| ihfft2 | 12/12 | +60.3% | 2.52× | 12 / 0 / 0 |
| fftn | 12/12 | +47.5% | 1.91× | 11 / 1 / 0 |
| ifftn | 12/12 | +48.0% | 1.92× | 12 / 0 / 0 |
| rfftn | 12/12 | +49.1% | 1.96× | 12 / 0 / 0 |
| irfftn | 12/12 | +50.4% | 2.01× | 12 / 0 / 0 |
| hfftn | 12/12 | +47.0% | 1.89× | 12 / 0 / 0 |
| ihfftn | 12/12 | +47.7% | 1.91× | 12 / 0 / 0 |
| welch | 8/8 | +37.9% | 1.61× | 8 / 0 / 0 |
| csd | 8/8 | +42.0% | 1.72× | 8 / 0 / 0 |
| spectrogram | 8/8 | +38.8% | 1.63× | 8 / 0 / 0 |
| periodogram | 8/8 | +15.1% | 1.18× | 5 / 3 / 0 |
| stft | 8/8 | +47.3% | 1.90× | 8 / 0 / 0 |
| istft | 8/8 | +33.3% | 1.50× | 8 / 0 / 0 |
| dct | 32/32 | +45.9% | 1.85× | 32 / 0 / 0 |
| idct | 32/32 | +45.8% | 1.85× | 32 / 0 / 0 |
| dst | 32/32 | +45.9% | 1.85× | 32 / 0 / 0 |
| idst | 32/32 | +46.0% | 1.85× | 32 / 0 / 0 |
| dctn | 32/32 | +44.1% | 1.79× | 32 / 0 / 0 |
| idctn | 32/32 | +44.2% | 1.79× | 32 / 0 / 0 |
| dstn | 32/32 | +44.3% | 1.80× | 32 / 0 / 0 |
| idstn | 32/32 | +44.6% | 1.81× | 32 / 0 / 0 |
| fht | 8/8 | +83.3% | 5.97× | 8 / 0 / 0 |
| ifht | 8/8 | +82.4% | 5.69× | 8 / 0 / 0 |
| fftconvolve | 8/8 | +58.2% | 2.39× | 8 / 0 / 0 |
| oaconvolve | 8/8 | +41.7% | 1.71× | 8 / 0 / 0 |
| correlate | 8/8 | +56.0% | 2.27× | 8 / 0 / 0 |
| resample | 8/8 | +58.4% | 2.40× | 8 / 0 / 0 |
| hilbert | 8/8 | +55.3% | 2.24× | 8 / 0 / 0 |
| **All cases** | 600/600 | +51.4% | 2.06× | 596 / 4 / 0 |

No slower median ratios in this group.

## PyTorch CPU

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| Complex FFT | 80/80 | +50.1% | 2.01× | 78 / 2 / 0 |
| Real FFT | 80/80 | +60.6% | 2.54× | 80 / 0 / 0 |
| Hermitian FFT | 80/80 | +63.8% | 2.76× | 80 / 0 / 0 |
| STFT | 16/16 | +64.4% | 2.81× | 16 / 0 / 0 |
| **All cases** | 256/256 | +58.9% | 2.44× | 254 / 2 / 0 |

### Individual operations

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| fft | 16/16 | +59.3% | 2.46× | 16 / 0 / 0 |
| ifft | 16/16 | +59.8% | 2.49× | 16 / 0 / 0 |
| rfft | 16/16 | +65.1% | 2.86× | 16 / 0 / 0 |
| irfft | 16/16 | +65.6% | 2.91× | 16 / 0 / 0 |
| hfft | 16/16 | +69.2% | 3.24× | 16 / 0 / 0 |
| ihfft | 16/16 | +63.6% | 2.75× | 16 / 0 / 0 |
| fft2 | 12/12 | +49.0% | 1.96× | 12 / 0 / 0 |
| ifft2 | 12/12 | +50.6% | 2.03× | 12 / 0 / 0 |
| rfft2 | 12/12 | +51.7% | 2.07× | 12 / 0 / 0 |
| irfft2 | 12/12 | +67.5% | 3.08× | 12 / 0 / 0 |
| hfft2 | 12/12 | +67.7% | 3.10× | 12 / 0 / 0 |
| ihfft2 | 12/12 | +62.2% | 2.65× | 12 / 0 / 0 |
| fftn | 12/12 | +33.6% | 1.51× | 11 / 1 / 0 |
| ifftn | 12/12 | +35.4% | 1.55× | 11 / 1 / 0 |
| rfftn | 12/12 | +42.2% | 1.73× | 12 / 0 / 0 |
| irfftn | 12/12 | +62.3% | 2.66× | 12 / 0 / 0 |
| hfftn | 12/12 | +62.7% | 2.68× | 12 / 0 / 0 |
| ihfftn | 12/12 | +53.3% | 2.14× | 12 / 0 / 0 |
| stft | 8/8 | +52.5% | 2.11× | 8 / 0 / 0 |
| istft | 8/8 | +73.2% | 3.74× | 8 / 0 / 0 |
| **All cases** | 256/256 | +58.9% | 2.44× | 254 / 2 / 0 |

No slower median ratios in this group.

## Output checks

All 856 cases executed at least one native transform. Before timing, compare shapes, dtypes and relative L2 errors, including tuple outputs. The largest relative errors by precision were

- 32-bit scalars 3.95e-07
- 64-bit scalars 1.02e-15
