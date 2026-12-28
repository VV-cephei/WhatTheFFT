# Third Ryzen 7 3700X run

[Source under test](https://github.com/VV-cephei/WhatTheFFT/commit/f768d59dcac558e23cd1c85c0921135f8048e397) · [New lengths](holdout.csv) · [Forward errors](accuracy.csv) · [Inverse errors](accuracy-inverse.csv)

[Scorecard](SCORECARD.md) · [Native timings](native) · [Host timings](hosts) · [Every standalone loss](SCORECARD.md#standalone-ties-and-losses) · [Every host loss](SCORECARD.md#host-ties-and-losses)

[Repeat on the earlier cases with the original reference versions](replay)

WhatTheFFT beat the fastest of the three standalone libraries in **485 of 516 forward cases** and **485 of 516 inverse cases**. Geometric mean speedups were 1.53× forward and 1.54× inverse. On the new lengths alone it won **358 of 384** comparisons in each direction. A win uses the median of paired time ratios. The same counts in both directions include different cases.

![Standalone speedup by length in each direction](speedup.png)

The ten host comparisons produced **600 wins in 608 cases**. Of these 608 cases, 587 improved by more than 5%, 15 were within 5%, and six took more than 5% longer. The 782-point length accounted for all six SciPy losses and the only OpenCV loss. The slowest relative result in a host was OpenCV's 17 rows of 782 complex doubles, which took 70.2% longer than stock. One LAMMPS loop on a 32³ mesh took 1.04% longer. The scorecard shows both the fixed workloads and the additional tests for each host.

The [AVTX tests](hosts/standard/avtx-candidate.txt) passed 216 configurations in the opt-in build. [Stock AVTX](hosts/standard/avtx-stock.txt) accepted 204 and declined 12 real transforms at lengths 678, 686 and 782. Declined configurations do not count toward any speed results.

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

## Measurement conditions

The code was frozen at `f768d59dcac558e23cd1c85c0921135f8048e397` before drawing the new lengths. All 24 native CSVs identify the same WhatTheFFT library. The Python extension and the eight native host probes used that library too.

- The test machine ran Linux x86-64 on an AMD Ryzen 7 3700X. GCC 11.4 built the library in Release mode with `WTFFT_TUNE_NATIVE=ON` and runtime AVX2/FMA dispatch. Timed suites ran sequentially on logical CPU 3. Open MPI controlled placement for the two-rank simulation. The workstation was shared. Machine load, memory alignment and FFTW planning can change close results.
- Each standalone benchmark timed unnormalized, out-of-place execution with one worker and reusable plans. A case includes three complete cycles through the 24 possible call orders, shuffled into 72 paired timing blocks. Verification checks the inputs and compares every row against FFTW before timing. Inverse real plans preserve their compact input.
- The references were FFTW 3.3.10 MEASURE with AVX2 available, Intel oneMKL 2026.3 sequential LP64, and PocketFFT C++ commit `2b80f5e8f323e5c5f5aa8f4f579265d9c364728d` with one cached plan. The [previous run](../3700x-v2) used FFTW 3.3.8 and different additional lengths. Changes in win counts between those samples cannot isolate the effect of the new kernels.
- The [ten integrations](../../../integrations) compare specific operations using opt-in adapters. CPython 3.10.12 used NumPy 1.26.4, SciPy 1.15.3 and PyTorch 2.11.0+cpu. Native comparisons include JUCE's Linux fallback, OpenCV without IPP or OpenCL, Blender's synchronous one-worker ocean harness and FLINT's approximate d1c DFT. FLINT uses an explicit mixed-radix plan when automatic planning declines a length. Its exact integer and polynomial routines are outside the test.
- Six projects use the twelve new lengths below 1,024. FFmpeg also checks those lengths for numerical correctness and uses a second sample rate and impulse in timed audio filters. LAMMPS uses additional PPPM grids. JUCE and Audacity keep their power-of-two inputs. A project with more timed cases contributes more to the combined count. Each guide describes which costs are included.

## Reproduction

Use the [benchmark guide](../../README.md) to install the reference libraries. Run the following from the repository root with a free CPU and a prefix containing the FFTW 3.3.10 development files. This keeps the source used for measurement separate from the newer reporting tools.

```sh
out="$PWD/benchmarks/results/3700x-v3"
run="$PWD/build/reproduce-v3"
mkdir -p "$run"
git worktree add --detach "$run/source" f768d59dcac558e23cd1c85c0921135f8048e397
(
  cd "$run/source"
  export KINDS="c128 c64 r64 r32 ic128 ic64 ir64 ir32"
  REPLAY="$out/holdout.csv" CPU=3 BENCH_DIR="$run/native" bash benchmarks/suite.sh
  cp "$run/native/holdout.csv" "$run/"
)
```

For a new run, use the same worktree and lengths for the [accuracy checks](../../README.md#check-both-signs-and-compare-revisions) and [host builds](../../../integrations#validate-all-ten). Supply `--holdout "$run/holdout.csv"` to the host runner. Install WhatTheFFT from the worktree into a clean environment. To match the native tuning, use `CMAKE_ARGS="-DWTFFT_TUNE_NATIVE=ON" python -m pip install "$run/source"`.

To regenerate the published report and plot from the saved CSVs, run these commands from the main checkout. Matplotlib is optional for the report.

```sh
out=benchmarks/results/3700x-v3
python benchmarks/report.py "$out" --with-inverse --with-accuracy --list-losses > "$out/SCORECARD.md"
python benchmarks/plot.py "$out" --with-inverse --output "$out/speedup.png"
```
