# SciPy and PyTorch adapter timings

Each case compares a stock CPU call to the same call with WhatTheFFT enabled. The geometric mean gives each case equal weight. Negative time saved means the adapter took longer. The 5% band counts faster by more than 5%, within 5% and slower by more than 5%.

Additional shapes and explicit normalization, seed `1009100244`.

## Change from the previous build

Each build is compared to its own stock measurements. The last column gives the relative reduction in the adapter-to-stock ratio.

| Scope | Previous wins | Current wins | Previous time saved | Current time saved | Reduction |
|---|---:|---:|---:|---:|---:|
| SciPy | 598/600 | 597/600 | +49.6% | +51.1% | +2.9% |
| SciPy Complex FFT | 80/80 | 80/80 | +54.0% | +55.2% | +2.5% |
| SciPy Real FFT | 80/80 | 80/80 | +55.3% | +56.7% | +3.0% |
| SciPy Hermitian FFT | 80/80 | 80/80 | +52.6% | +54.5% | +4.0% |
| SciPy Spectral estimates | 32/32 | 31/32 | +30.5% | +32.1% | +2.3% |
| SciPy STFT | 16/16 | 16/16 | +38.4% | +39.8% | +2.2% |
| SciPy DCT | 126/128 | 126/128 | +42.6% | +44.0% | +2.4% |
| SciPy DST | 128/128 | 128/128 | +44.3% | +46.3% | +3.6% |
| SciPy Hankel | 16/16 | 16/16 | +84.2% | +83.9% | -1.5% |
| SciPy Signal processing | 40/40 | 40/40 | +52.9% | +54.4% | +3.2% |
| PyTorch CPU | 255/256 | 256/256 | +61.4% | +61.3% | -0.2% |
| PyTorch CPU Complex FFT | 79/80 | 80/80 | +50.0% | +50.1% | +0.1% |
| PyTorch CPU Real FFT | 80/80 | 80/80 | +63.8% | +63.9% | +0.3% |
| PyTorch CPU Hermitian FFT | 80/80 | 80/80 | +66.6% | +66.4% | -0.6% |
| PyTorch CPU STFT | 16/16 | 16/16 | +69.7% | +69.1% | -1.8% |
| **All cases** | 853/856 | 853/856 | +53.5% | +54.4% | +2.0% |

## Across both adapters

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| scipy | 597/600 | +51.1% | 2.04× | 596 / 2 / 2 |
| torch | 256/256 | +61.3% | 2.58× | 254 / 2 / 0 |
| **All cases** | 853/856 | +54.4% | 2.19× | 850 / 4 / 2 |

## SciPy

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| Complex FFT | 80/80 | +55.2% | 2.23× | 80 / 0 / 0 |
| Real FFT | 80/80 | +56.7% | 2.31× | 80 / 0 / 0 |
| Hermitian FFT | 80/80 | +54.5% | 2.20× | 80 / 0 / 0 |
| Spectral estimates | 31/32 | +32.1% | 1.47× | 30 / 2 / 0 |
| STFT | 16/16 | +39.8% | 1.66× | 16 / 0 / 0 |
| DCT | 126/128 | +44.0% | 1.79× | 126 / 0 / 2 |
| DST | 128/128 | +46.3% | 1.86× | 128 / 0 / 0 |
| Hankel | 16/16 | +83.9% | 6.22× | 16 / 0 / 0 |
| Signal processing | 40/40 | +54.4% | 2.19× | 40 / 0 / 0 |
| **All cases** | 597/600 | +51.1% | 2.04× | 596 / 2 / 2 |

### Individual operations

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| fft | 16/16 | +59.8% | 2.49× | 16 / 0 / 0 |
| ifft | 16/16 | +61.2% | 2.58× | 16 / 0 / 0 |
| rfft | 16/16 | +58.0% | 2.38× | 16 / 0 / 0 |
| irfft | 16/16 | +58.0% | 2.38× | 16 / 0 / 0 |
| hfft | 16/16 | +56.9% | 2.32× | 16 / 0 / 0 |
| ihfft | 16/16 | +55.1% | 2.23× | 16 / 0 / 0 |
| fft2 | 12/12 | +50.0% | 2.00× | 12 / 0 / 0 |
| ifft2 | 12/12 | +51.9% | 2.08× | 12 / 0 / 0 |
| rfft2 | 12/12 | +55.8% | 2.26× | 12 / 0 / 0 |
| irfft2 | 12/12 | +58.0% | 2.38× | 12 / 0 / 0 |
| hfft2 | 12/12 | +55.7% | 2.26× | 12 / 0 / 0 |
| ihfft2 | 12/12 | +53.6% | 2.15× | 12 / 0 / 0 |
| fftn | 12/12 | +51.3% | 2.05× | 12 / 0 / 0 |
| ifftn | 12/12 | +51.8% | 2.08× | 12 / 0 / 0 |
| rfftn | 12/12 | +54.3% | 2.19× | 12 / 0 / 0 |
| irfftn | 12/12 | +55.1% | 2.23× | 12 / 0 / 0 |
| hfftn | 12/12 | +53.4% | 2.14× | 12 / 0 / 0 |
| ihfftn | 12/12 | +51.3% | 2.06× | 12 / 0 / 0 |
| welch | 8/8 | +35.5% | 1.55× | 8 / 0 / 0 |
| csd | 8/8 | +39.8% | 1.66× | 8 / 0 / 0 |
| spectrogram | 8/8 | +38.4% | 1.62× | 8 / 0 / 0 |
| periodogram | 7/8 | +10.9% | 1.12× | 6 / 2 / 0 |
| stft | 8/8 | +45.9% | 1.85× | 8 / 0 / 0 |
| istft | 8/8 | +32.9% | 1.49× | 8 / 0 / 0 |
| dct | 32/32 | +44.5% | 1.80× | 32 / 0 / 0 |
| idct | 32/32 | +44.7% | 1.81× | 32 / 0 / 0 |
| dst | 32/32 | +45.4% | 1.83× | 32 / 0 / 0 |
| idst | 32/32 | +45.3% | 1.83× | 32 / 0 / 0 |
| dctn | 31/32 | +43.5% | 1.77× | 31 / 0 / 1 |
| idctn | 31/32 | +43.3% | 1.76× | 31 / 0 / 1 |
| dstn | 32/32 | +47.2% | 1.89× | 32 / 0 / 0 |
| idstn | 32/32 | +47.2% | 1.89× | 32 / 0 / 0 |
| fht | 8/8 | +84.4% | 6.43× | 8 / 0 / 0 |
| ifht | 8/8 | +83.4% | 6.02× | 8 / 0 / 0 |
| fftconvolve | 8/8 | +59.1% | 2.44× | 8 / 0 / 0 |
| oaconvolve | 8/8 | +39.7% | 1.66× | 8 / 0 / 0 |
| correlate | 8/8 | +55.2% | 2.23× | 8 / 0 / 0 |
| resample | 8/8 | +61.3% | 2.59× | 8 / 0 / 0 |
| hilbert | 8/8 | +53.9% | 2.17× | 8 / 0 / 0 |
| **All cases** | 597/600 | +51.1% | 2.04× | 596 / 2 / 2 |

### Largest relative slowdowns

| Operation | Bits per scalar | Batch | Shape | Parameter | Stock µs | Adapter µs | Time saved |
|---|---:|---:|---|---|---:|---:|---:|
| idctn | 32 | 1 | 40x63 | 1 | 37.32 | 42.18 | -9.3% |
| dctn | 32 | 1 | 40x63 | 1 | 36.29 | 39.79 | -9.2% |
| periodogram | 32 | 1 | 64000 | nfft=945 | 123.25 | 124.36 | -1.5% |

## PyTorch CPU

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| Complex FFT | 80/80 | +50.1% | 2.00× | 78 / 2 / 0 |
| Real FFT | 80/80 | +63.9% | 2.77× | 80 / 0 / 0 |
| Hermitian FFT | 80/80 | +66.4% | 2.98× | 80 / 0 / 0 |
| STFT | 16/16 | +69.1% | 3.24× | 16 / 0 / 0 |
| **All cases** | 256/256 | +61.3% | 2.58× | 254 / 2 / 0 |

### Individual operations

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| fft | 16/16 | +62.8% | 2.69× | 16 / 0 / 0 |
| ifft | 16/16 | +62.1% | 2.64× | 16 / 0 / 0 |
| rfft | 16/16 | +72.5% | 3.64× | 16 / 0 / 0 |
| irfft | 16/16 | +72.7% | 3.66× | 16 / 0 / 0 |
| hfft | 16/16 | +75.0% | 3.99× | 16 / 0 / 0 |
| ihfft | 16/16 | +70.6% | 3.41× | 16 / 0 / 0 |
| fft2 | 12/12 | +42.5% | 1.74× | 12 / 0 / 0 |
| ifft2 | 12/12 | +42.4% | 1.74× | 12 / 0 / 0 |
| rfft2 | 12/12 | +47.5% | 1.91× | 12 / 0 / 0 |
| irfft2 | 12/12 | +60.5% | 2.53× | 12 / 0 / 0 |
| hfft2 | 12/12 | +65.0% | 2.86× | 12 / 0 / 0 |
| ihfft2 | 12/12 | +57.5% | 2.35× | 12 / 0 / 0 |
| fftn | 12/12 | +36.2% | 1.57× | 11 / 1 / 0 |
| ifftn | 12/12 | +37.3% | 1.59× | 11 / 1 / 0 |
| rfftn | 12/12 | +52.6% | 2.11× | 12 / 0 / 0 |
| irfftn | 12/12 | +63.7% | 2.76× | 12 / 0 / 0 |
| hfftn | 12/12 | +64.8% | 2.84× | 12 / 0 / 0 |
| ihfftn | 12/12 | +56.7% | 2.31× | 12 / 0 / 0 |
| stft | 8/8 | +63.5% | 2.74× | 8 / 0 / 0 |
| istft | 8/8 | +73.9% | 3.83× | 8 / 0 / 0 |
| **All cases** | 256/256 | +61.3% | 2.58× | 254 / 2 / 0 |

No slower median ratios in this group.

## Output checks

All 856 cases executed at least one native transform. Before timing, compare shapes, dtypes and relative L2 errors, including tuple outputs. The largest relative errors by precision were

- 32-bit scalars 4.6e-07
- 64-bit scalars 9.54e-16
