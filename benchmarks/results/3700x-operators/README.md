# SciPy and PyTorch CPU adapters on a Ryzen 7 3700X

[Previous source](https://github.com/VV-cephei/WhatTheFFT/commit/6153b3ed5ea00f32723788dd4a6e7e0865fa4d3b) · [Measured source](https://github.com/VV-cephei/WhatTheFFT/commit/8a7623009d2a454de0b86971c8c1451380843db0) · [Standard comparison](standard/CHANGES.md) · [Additional comparison](additional/CHANGES.md)

WhatTheFFT took less time than the stock framework call in **1,693 of 1,712 cases (98.9%)**. The geometric mean time reduction was **52.4%**. The standard grid was used during development. On the additional grid, the win rate was **97.8%**. The two grids have no shared combination of host, operation, precision, batch and shape.

| Scope | Previous wins | Current wins | Current time saved | Current speedup |
|---|---:|---:|---:|---:|
| Standard | 536/856 | 856/856 | 53.8% | 2.16× |
| Additional | 508/856 | 837/856 | 51.0% | 2.04× |
| SciPy | 723/1,200 | 1,188/1,200 | 49.7% | 1.99× |
| PyTorch CPU | 321/512 | 505/512 | 58.3% | 2.40× |
| **All cases** | 1,044/1,712 | 1,693/1,712 | 52.4% | 2.10× |

The two grids and the two framework rows are different breakdowns of the same 1,712 cases. Each build ran against its own matching stock calls. There were 1,681 wins by more than 5%, 13 cases within 5% and 18 losses by more than 5%. Small wins can change with system load. These measurements cover warm, single-worker Python calls, including output allocation. They exclude setup and planning. The [standalone library and ten-project results](../3700x-v3) use a different source revision and test suite.

On the standard grid, SciPy cosine transforms went from taking 40.2% more time than stock to taking 45.0% less, and sine transforms went from taking 43.0% more time to taking 45.2% less. The new build handles multiple axes in a native plan, reuses plans for repeated layouts, exchanges eligible CPU tensors using DLPack and combines windowing and overlap-add in real inverse STFT.

## Remaining slowdowns

All 19 were on the additional grid. Twelve involved single-precision SciPy sine or cosine transforms at 54×81. The largest slowdown was 25.5%. The six complex PyTorch FFT losses were at 35×11 or 7×13×27. A 5,000-sample PyTorch STFT also took longer.

| Host | Operation | Scalar bits | Batch | Shape | Parameter | Stock µs | Adapter µs | More time |
|---|---|---:|---:|---|---|---:|---:|---:|
| scipy | `dctn` | 32 | 1 | 54x81 | 2 | 27.10 | 33.85 | 25.5% |
| scipy | `idctn` | 32 | 1 | 54x81 | 3 | 26.83 | 33.28 | 24.2% |
| scipy | `idctn` | 32 | 1 | 54x81 | 2 | 26.22 | 32.01 | 21.1% |
| scipy | `dctn` | 32 | 1 | 54x81 | 3 | 26.39 | 31.92 | 21.0% |
| scipy | `dctn` | 32 | 1 | 54x81 | 4 | 28.57 | 34.08 | 18.9% |
| scipy | `idctn` | 32 | 1 | 54x81 | 4 | 28.82 | 33.85 | 17.7% |
| scipy | `dstn` | 32 | 1 | 54x81 | 2 | 27.59 | 32.45 | 17.7% |
| scipy | `idstn` | 32 | 1 | 54x81 | 3 | 27.63 | 32.34 | 17.2% |
| scipy | `dstn` | 32 | 1 | 54x81 | 3 | 27.70 | 32.04 | 15.9% |
| scipy | `idstn` | 32 | 1 | 54x81 | 2 | 27.71 | 31.76 | 15.0% |
| torch | `fftn` | 64 | 1 | 7x13x27 | ortho | 24.70 | 28.32 | 14.8% |
| torch | `ifft2` | 64 | 6 | 35x11 | forward | 18.55 | 21.23 | 14.5% |
| torch | `fft2` | 64 | 6 | 35x11 | forward | 18.57 | 21.05 | 13.7% |
| scipy | `dstn` | 32 | 1 | 54x81 | 4 | 30.02 | 33.86 | 12.9% |
| torch | `ifftn` | 64 | 1 | 7x13x27 | ortho | 25.09 | 28.15 | 12.8% |
| scipy | `idstn` | 32 | 1 | 54x81 | 4 | 30.22 | 33.96 | 12.0% |
| torch | `ifft2` | 32 | 6 | 35x11 | forward | 18.89 | 20.50 | 9.2% |
| torch | `stft` | 32 | 1 | 5000 | nfft=128 win=128 hop=25 | 49.43 | 52.95 | 5.9% |
| torch | `fft2` | 32 | 6 | 35x11 | forward | 19.63 | 20.72 | 4.8% |

The parameter for DCT and DST is the basis type. Times are medians. Each percentage comes from the median of paired ratios, so it can differ slightly from the ratio of the two medians.

## Reproduction and validation

Both wheels were built from Git archives with GCC 11.4, Release and `WTFFT_TUNE_NATIVE=ON`. Both ran on Linux with Python 3.10.12, NumPy 1.26.4, SciPy 1.15.3 and PyTorch 2.11.0+cpu. The benchmark used CPU 3 with one worker. Each adapter had to execute native code, match the stock output shapes and dtypes, and pass a relative L2 check before timing. Maximum errors in the measured build were 4.46×10⁻⁷ for 32-bit scalars and 1.02×10⁻¹⁵ for 64-bit scalars.

Use the [benchmark instructions](../../README.md#scipy-and-pytorch-cpu-operations) with the same [driver](../../operators.py) and [reporter](../../report_operators.py) for both installed wheels. Omit the seed for the standard cases. For the additional grid use `--seed 2322998016`, the first eight hexadecimal digits of the measured commit interpreted as an unsigned integer. This changes the shapes and data and uses explicit axes and other normalizations for Fourier calls. The run order was standard previous, standard current, additional current, additional previous.

Each CSV contains 856 rows and its matching block file has 16 paired measurements per row. The report script verified every block and summary.

| Grid | Previous wheel | Current wheel |
|---|---|---|
| Standard | [Timings](standard/before/operators.csv) · [Blocks](standard/before/blocks.csv) | [Timings](standard/after/operators.csv) · [Blocks](standard/after/blocks.csv) |
| Additional | [Timings](additional/before/operators.csv) · [Blocks](additional/before/blocks.csv) | [Timings](additional/after/operators.csv) · [Blocks](additional/after/blocks.csv) |
