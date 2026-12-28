# Third Ryzen 7 3700X run

[Source under test](https://github.com/VV-cephei/WhatTheFFT/commit/f768d59dcac558e23cd1c85c0921135f8048e397) · [New lengths](holdout.csv) · [Forward errors](accuracy.csv) · [Inverse errors](accuracy-inverse.csv)

## Sampling

This run separates a fixed grid from 60 newly drawn non-power-of-two lengths. The [selection rule](../../holdout.py) takes the first eight hexadecimal digits of the tested commit as its random seed. Before drawing, it excludes the development list, the [previous sample](../3700x-v1/holdout.csv) and [other timed lengths](../../extra_lengths.csv). The set is disjoint by transform length. Sizes in the new sample become regression cases for future optimizations.

Each direction includes 132 standard cases and 384 cases from the new lengths. The latter cover six factor families and five size bands, with two lengths per family per band. All 60 run at batch one. The 36 below 16,384 also run at batch eight. Each size and batch combination covers complex and real transforms in single and double precision. This sampling gives difficult lengths more weight than many applications would.

Use Python 3.10 or later from the repository root to reproduce the draw. The script writes rows in the order used by the benchmark.

```sh
out=benchmarks/results/3700x-v3
python benchmarks/holdout.py --seed 4150842781 \
  --exclude benchmarks/results/3700x-v1/holdout.csv \
  --exclude benchmarks/extra_lengths.csv | cmp - "$out/holdout.csv"
```

## Accuracy and tests

The [accuracy program](../../accuracy.py) checked 784 forward and 784 normalized inverse results. It generates independent inverse inputs and includes random and cancellation-heavy data. The small reference is a direct DFT at 80 decimal digits. Larger cases use SciPy extended precision with a 64-bit significand. Values below are upper bounds rounded up from the recorded relative L2 errors.

| Direction | Single precision | Double precision |
|---|---:|---:|
| Forward | 3.31 × 10⁻⁷ | 8.87 × 10⁻¹⁶ |
| Inverse | 3.37 × 10⁻⁷ | 8.70 × 10⁻¹⁶ |

The [C ABI check](../../../tests/check_abi.py) exercised each case in place and out of place. All three native test programs passed in each configuration.

| Build | ABI cases | Maximum length |
|---|---:|---:|
| GCC 11.4, release with native tuning | 23,000 | 2²² |
| GCC 11.4, portable path | 22,944 | 2¹⁹ |
| Clang 21, release | 22,944 | 2¹⁹ |
| AddressSanitizer and UndefinedBehaviorSanitizer | 22,928 | 2¹⁸ |

A separate sanitizer check covered 64 large cases through 2²². A wheel built from the source distribution passed 459 tests with NumPy 1.26.4 and PyTorch installed. A second environment with NumPy 2.2.6 passed 374 tests and skipped the PyTorch module because that dependency was absent.
