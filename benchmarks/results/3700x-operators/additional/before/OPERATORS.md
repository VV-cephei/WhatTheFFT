# SciPy and PyTorch adapter timings

Each case compares a stock CPU call to the same call with WhatTheFFT enabled. The geometric mean gives each case equal weight. Negative time saved means the adapter took longer. The 5% band counts faster by more than 5%, within 5% and slower by more than 5%.

Additional shapes and explicit normalization, seed `2322998016`.

## Across both adapters

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| scipy | 350/600 | +14.4% | 1.17× | 320 / 47 / 233 |
| torch | 158/256 | +24.7% | 1.33× | 149 / 15 / 92 |
| **All cases** | 508/856 | +17.6% | 1.21× | 469 / 62 / 325 |

## SciPy

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| Complex FFT | 63/80 | +39.2% | 1.65× | 62 / 5 / 13 |
| Real FFT | 70/80 | +38.6% | 1.63× | 66 / 9 / 5 |
| Hermitian FFT | 69/80 | +35.9% | 1.56× | 63 / 8 / 9 |
| Spectral estimates | 29/32 | +12.3% | 1.14× | 22 / 9 / 1 |
| STFT | 15/16 | +16.7% | 1.20× | 11 / 4 / 1 |
| DCT | 28/128 | -38.1% | 0.72× | 24 / 4 / 100 |
| DST | 26/128 | -34.6% | 0.74× | 24 / 2 / 102 |
| Hankel | 16/16 | +80.6% | 5.15× | 16 / 0 / 0 |
| Signal processing | 34/40 | +46.5% | 1.87× | 32 / 6 / 2 |
| **All cases** | 350/600 | +14.4% | 1.17× | 320 / 47 / 233 |

### Individual operations

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| fft | 16/16 | +50.1% | 2.00× | 16 / 0 / 0 |
| ifft | 16/16 | +51.4% | 2.06× | 16 / 0 / 0 |
| rfft | 15/16 | +47.2% | 1.89× | 15 / 1 / 0 |
| irfft | 15/16 | +47.9% | 1.92× | 15 / 1 / 0 |
| hfft | 15/16 | +45.9% | 1.85× | 15 / 0 / 1 |
| ihfft | 15/16 | +44.5% | 1.80× | 15 / 0 / 1 |
| fft2 | 7/12 | +28.9% | 1.41× | 7 / 1 / 4 |
| ifft2 | 7/12 | +29.1% | 1.41× | 7 / 1 / 4 |
| rfft2 | 9/12 | +34.0% | 1.51× | 8 / 1 / 3 |
| irfft2 | 11/12 | +37.5% | 1.60× | 9 / 3 / 0 |
| hfft2 | 9/12 | +35.1% | 1.54× | 9 / 2 / 1 |
| ihfft2 | 9/12 | +30.2% | 1.43× | 8 / 1 / 3 |
| fftn | 8/12 | +30.7% | 1.44× | 8 / 2 / 2 |
| ifftn | 9/12 | +31.5% | 1.46× | 8 / 1 / 3 |
| rfftn | 9/12 | +25.1% | 1.34× | 9 / 2 / 1 |
| irfftn | 11/12 | +29.8% | 1.42× | 10 / 1 / 1 |
| hfftn | 11/12 | +27.1% | 1.37× | 9 / 2 / 1 |
| ihfftn | 10/12 | +22.3% | 1.29× | 7 / 3 / 2 |
| welch | 8/8 | +14.6% | 1.17× | 7 / 1 / 0 |
| csd | 8/8 | +17.7% | 1.21× | 7 / 1 / 0 |
| spectrogram | 8/8 | +15.7% | 1.19× | 7 / 1 / 0 |
| periodogram | 5/8 | +0.2% | 1.00× | 1 / 6 / 1 |
| stft | 7/8 | +15.9% | 1.19× | 5 / 2 / 1 |
| istft | 8/8 | +17.4% | 1.21× | 6 / 2 / 0 |
| dct | 12/32 | +2.7% | 1.03× | 10 / 2 / 20 |
| idct | 12/32 | +3.8% | 1.04× | 10 / 2 / 20 |
| dst | 12/32 | +7.5% | 1.08× | 11 / 1 / 20 |
| idst | 12/32 | +7.3% | 1.08× | 11 / 1 / 20 |
| dctn | 2/32 | -97.9% | 0.51× | 2 / 0 / 30 |
| idctn | 2/32 | -96.5% | 0.51× | 2 / 0 / 30 |
| dstn | 1/32 | -97.0% | 0.51× | 1 / 0 / 31 |
| idstn | 1/32 | -94.7% | 0.51× | 1 / 0 / 31 |
| fht | 8/8 | +80.7% | 5.17× | 8 / 0 / 0 |
| ifht | 8/8 | +80.5% | 5.13× | 8 / 0 / 0 |
| fftconvolve | 6/8 | +52.0% | 2.09× | 6 / 2 / 0 |
| oaconvolve | 7/8 | +29.1% | 1.41× | 6 / 2 / 0 |
| correlate | 7/8 | +50.8% | 2.03× | 6 / 2 / 0 |
| resample | 8/8 | +53.6% | 2.15× | 8 / 0 / 0 |
| hilbert | 6/8 | +43.4% | 1.77× | 6 / 0 / 2 |
| **All cases** | 350/600 | +14.4% | 1.17× | 320 / 47 / 233 |

### Largest relative slowdowns

| Operation | Bits per scalar | Batch | Shape | Parameter | Stock µs | Adapter µs | Time saved |
|---|---:|---:|---|---|---:|---:|---:|
| dstn | 32 | 4 | 11x5 | 1 | 12.19 | 30.02 | -146.5% |
| dstn | 32 | 4 | 11x5 | 2 | 12.21 | 30.23 | -145.2% |
| idstn | 32 | 4 | 11x5 | 1 | 12.32 | 29.99 | -145.0% |
| dctn | 32 | 4 | 11x5 | 3 | 12.28 | 29.71 | -143.2% |
| dstn | 32 | 1 | 13x12 | 3 | 11.81 | 28.45 | -143.1% |
| dctn | 32 | 4 | 11x5 | 1 | 12.16 | 29.52 | -142.8% |
| dctn | 32 | 4 | 11x5 | 2 | 12.37 | 30.21 | -142.3% |
| idctn | 32 | 4 | 11x5 | 3 | 12.59 | 30.21 | -140.5% |
| idctn | 32 | 1 | 13x12 | 2 | 11.92 | 28.64 | -140.3% |
| idctn | 32 | 4 | 11x5 | 1 | 12.41 | 29.91 | -140.3% |

## PyTorch CPU

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| Complex FFT | 45/80 | +10.3% | 1.11× | 42 / 4 / 34 |
| Real FFT | 45/80 | +25.5% | 1.34× | 43 / 4 / 33 |
| Hermitian FFT | 55/80 | +32.6% | 1.48× | 52 / 6 / 22 |
| STFT | 13/16 | +42.5% | 1.74× | 12 / 1 / 3 |
| **All cases** | 158/256 | +24.7% | 1.33× | 149 / 15 / 92 |

### Individual operations

| Operation | Wins | Time saved | Speedup | 5% band |
|---|---:|---:|---:|---:|
| fft | 11/16 | +38.8% | 1.63× | 11 / 0 / 5 |
| ifft | 11/16 | +39.6% | 1.66× | 11 / 0 / 5 |
| rfft | 10/16 | +47.4% | 1.90× | 10 / 1 / 5 |
| irfft | 10/16 | +48.0% | 1.92× | 10 / 1 / 5 |
| hfft | 14/16 | +53.4% | 2.15× | 14 / 2 / 0 |
| ihfft | 10/16 | +46.4% | 1.87× | 10 / 1 / 5 |
| fft2 | 6/12 | -15.1% | 0.87× | 6 / 0 / 6 |
| ifft2 | 6/12 | -15.6% | 0.87× | 6 / 0 / 6 |
| rfft2 | 6/12 | -8.5% | 0.92× | 6 / 0 / 6 |
| irfft2 | 6/12 | +11.9% | 1.14× | 6 / 0 / 6 |
| hfft2 | 8/12 | +23.2% | 1.30× | 7 / 1 / 4 |
| ihfft2 | 6/12 | +6.1% | 1.07× | 6 / 0 / 6 |
| fftn | 5/12 | -18.3% | 0.85× | 4 / 2 / 6 |
| ifftn | 6/12 | -16.0% | 0.86× | 4 / 2 / 6 |
| rfftn | 4/12 | -8.2% | 0.92× | 4 / 0 / 8 |
| irfftn | 9/12 | +23.3% | 1.30× | 7 / 2 / 3 |
| hfftn | 10/12 | +28.5% | 1.40× | 10 / 0 / 2 |
| ihfftn | 7/12 | +10.9% | 1.12× | 5 / 2 / 5 |
| stft | 7/8 | +51.1% | 2.04× | 6 / 1 / 1 |
| istft | 6/8 | +32.4% | 1.48× | 6 / 0 / 2 |
| **All cases** | 158/256 | +24.7% | 1.33× | 149 / 15 / 92 |

### Largest relative slowdowns

| Operation | Bits per scalar | Batch | Shape | Parameter | Stock µs | Adapter µs | Time saved |
|---|---:|---:|---|---|---:|---:|---:|
| rfft2 | 32 | 1 | 7x12 | forward | 6.76 | 19.55 | -190.3% |
| rfft2 | 64 | 1 | 7x12 | forward | 6.93 | 20.04 | -189.0% |
| fft2 | 64 | 1 | 7x12 | forward | 6.86 | 19.98 | -188.0% |
| fft2 | 32 | 1 | 7x12 | forward | 6.83 | 19.86 | -185.2% |
| ifft2 | 64 | 1 | 7x12 | forward | 6.83 | 18.58 | -176.0% |
| ifft2 | 32 | 1 | 7x12 | forward | 6.73 | 18.60 | -175.3% |
| fftn | 64 | 1 | 3x10x7 | ortho | 8.96 | 22.35 | -150.0% |
| ifftn | 64 | 1 | 3x10x7 | ortho | 8.77 | 21.70 | -147.3% |
| ifftn | 32 | 1 | 3x10x7 | ortho | 9.70 | 22.76 | -136.7% |
| rfftn | 32 | 1 | 3x10x7 | ortho | 10.13 | 23.47 | -134.9% |

## Output checks

All 856 cases executed at least one native transform. Before timing, compare shapes, dtypes and relative L2 errors, including tuple outputs. The largest relative errors by precision were

- 32-bit scalars 4.46e-07
- 64-bit scalars 9.62e-16
