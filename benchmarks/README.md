# Reproduce the native comparison

On x86-64 Linux install FFTW3 development headers and both precisions of its shared library, sequential Intel oneMKL with the LP64 interface and the [PocketFFT C++ header](https://github.com/mreineck/pocketfft/tree/2b80f5e8f323e5c5f5aa8f4f579265d9c364728d). Set `MKLROOT` and `POCKETFFT_ROOT`. The benchmark links vendor libraries separately from the runtime. Its executable is for local measurement only.

```sh
# Run all four forward transforms on a free logical CPU.
CPU=3 bash benchmarks/run.sh
# Or check a shorter batch sweep.
KINDS="c128 r32" CPU=3 BATCH=4 CYCLES=1 bash benchmarks/run.sh 64 480 1024 4096
# Prefix a kind with i to benchmark an unnormalized inverse transform.
KINDS="ic128 ic64 ir64 ir32" CPU=3 bash benchmarks/run.sh 240 273 1024 48000
```

Outputs go to `benchmarks/runs` by default. Choose an empty `BENCH_DIR` to retain multiple runs. Change `CPU` to an allowed core on the host. `FFTW_ROOT` optionally specifies a prefix for headers and libraries.

- `c128` and `c64` measure complex double and complex float. `r64` and `r32` measure real double and real float input with a compact complex result.
- All four implementations receive identical, 64-byte aligned, contiguous, out-of-place buffers. Use one CPU thread, scale one and the same direction for every implementation. The default sweep uses the forward sign. Plans are reused. Planning, allocation by the caller, input generation and verification are excluded from timing. Work inside a library call is timed.
- FFTW uses MEASURE. oneMKL uses a committed sequential DFTI descriptor. PocketFFT uses its public header API with a one-entry plan cache and multithreading disabled. WhatTheFFT uses the shared library. Both C++ compilation paths use local CPU tuning.
- Before timing, compare every implementation with FFTW on impulses, constants and seeded random arrays. Reject changed inputs or excessive relative L2 error. The reported error is the maximum per row over all trials. Agreement with FFTW is a cross-check, not an independent high-precision reference.
- Each cycle includes all 24 execution orders once, shuffled. Three cycles give 72 paired blocks. Repetition count is calibrated from the slowest implementation. Values in `*_ns` are median nanoseconds **per transform**. The `vs_*` columns are median paired WhatTheFFT time divided by competitor time. Below one favors WhatTheFFT. `wins_*` counts individual paired blocks.
- Timing variation and planning choices can flip close results. Rerun on the intended host with its actual shapes and batch sizes.

For real inverse transforms the input contains `n // 2 + 1` complex bins. The DC bin and the Nyquist bin for even lengths have zero imaginary part. FFTW plans request `FFTW_PRESERVE_INPUT` for these calls. Every library must leave its input unchanged.

## Full comparison and independent sizes

Use a release build on an idle machine. The scripts use Python 3.10 or newer and the Linux command-line tools. Set vendor prefixes as above. Install WhatTheFFT, NumPy, SciPy and mpmath in a virtual environment for the accuracy check. The script requires `long double` with more than 53 significand bits.

```sh
run="$PWD/build/results"
mkdir -p "$run"
CPU=3 BENCH_DIR="$run/native" SEED=569506105 bash benchmarks/suite.sh
cp "$run/native/holdout.csv" "$run/holdout.csv"
python benchmarks/accuracy.py --max-power 22 \
  --lengths $(awk -F, 'NR>1 {print $1}' "$run/holdout.csv") > "$run/accuracy.csv"
python benchmarks/report.py "$run" --native-only
```

To measure both directions, export `KINDS="c128 c64 r64 r32 ic128 ic64 ir64 ir32"` before invoking the suite in a new directory, then pass `--with-inverse` to the report command. The two scorecards use the same sizes and independent timings. Run `accuracy.py --inverse` with the same size options to check inverse numerical error separately.

The standard grid is 19 powers of two from 16 through 4,194,304 and 14 other lengths in four formats. A second grid uses a seeded draw of 60 non-powers of two outside the development list. The draw includes two lengths in each of five logarithmic ranges for each of six disjoint factor families. These cover even 2/3/5-smooth numbers, odd 3/5/7-smooth numbers, even multiples of 7, factors 11 or 13, larger factors in composites and primes. All 60 are timed at batch one. The 36 below 16,384 also run at batch eight. This distribution deliberately tests difficult lengths. It does not estimate the frequency of shapes in applications.

The accuracy sweep records relative L2 and absolute RMS error. It uses an 80-decimal-digit direct DFT for small cases and SciPy extended precision for larger ones. Input values include seeded random data and cancellation-heavy sequences. Independent reference calculations are never timed.

For project tests install PyTorch and follow the [build and validation guide](../integrations). Use `--output "$run/hosts" --holdout "$run/holdout.csv"` in the host runner. Generate a combined Markdown report with `python benchmarks/report.py "$run"`. The report requires complete case grids and the full sample counts. It rejects duplicate cases, nonpositive ratios and missing rows. The [first CPU run](results/3700x-v1) includes the data and environment.

Treat any validation case used to tune later builds as a regression test. Keep the original list for direct comparisons and draw a new disjoint set before assessing generalization.

## Comparing a later revision

Replay measured lengths first. This can detect regressions and includes cases used for tuning. Use a new output directory for every run.

```sh
CPU=3 BENCH_DIR=build/replay REPLAY=benchmarks/results/3700x-v1/holdout.csv \
  bash benchmarks/suite.sh
```

For a fresh draw, commit the implementation and all exclusions before sampling. By default the first eight hexadecimal digits of the commit select the seed. The extra lengths file records development measurements beyond the first sweep. Add another `--exclude` for every additional set of previously timed lengths. The generator fails if too few eligible lengths remain in a family and size range.

Once a bucket has fewer than two previously untimed sizes, the same grid can still serve as a regression test. Put any additional development lengths in a CSV with an `n` column and pass `--prefer-unseen FILE`. After hard exclusions, the generator samples uniformly from the untimed lengths first and fills any remaining slots from that bucket’s timed lengths. It reports every reused length on standard error. Report results on the untimed subset separately. Keep `--exclude` for every prior validation manifest.

```sh
CPU=3 BENCH_DIR=build/fresh bash benchmarks/suite.sh \
  --exclude benchmarks/results/3700x-v1/holdout.csv \
  --exclude benchmarks/extra_lengths.csv
```

The 132 standard cases are always the same. Only the second grid uses the new lengths. Some host interfaces also restrict input sizes. Keep the fixed cases visible when reporting results.

## Check both signs and compare revisions

The accuracy program accepts `--inverse` for normalized inverse transforms with independent complex data, including compact real spectra. It reconstructs the conjugate half of each small real spectrum for the direct high-precision reference. Save the two CSVs separately.

```sh
python benchmarks/accuracy.py --max-power 22 --inverse \
  --lengths $(awk -F, 'NR>1 {print $1}' "$run/holdout.csv") > "$run/accuracy-inverse.csv"
```

[Compare the first two builds](results/3700x-v2/CHANGES.md) or supply two new complete run folders. The comparison checks the CPU model, native build identities and exact case sets. It reports changes in wins and lists remaining losses. Omit `--figure` to run without Matplotlib.

```sh
python benchmarks/compare_runs.py benchmarks/results/3700x-v1 \
  benchmarks/results/3700x-v2 --figure comparison.png
```

## Auditing a result directory

Use the following command when a run includes both transform directions, both full accuracy files and the host workloads.

```sh
python benchmarks/report.py "$run" --with-inverse --with-accuracy --list-losses
```

The report checks the CPU model, WhatTheFFT revision and shared-library hash, FFTW builds, oneMKL version, PocketFFT header hash and cache settings across all native CSVs. It also requires complete timing cycles, positive repetition counts and valid per-reference block win counts. The comparison tool rejects changes of CPU or reference libraries between runs. Check machine load and compiler flags separately.

`--with-accuracy` expects a complete numerical sweep through 2²² for every requested direction. It checks reference methods, lengths, input patterns, relative error and absolute RMS. `--list-losses` shows every tie and slowdown. For each native case it reports how many timing blocks WhatTheFFT won against the best paired reference. These counts describe the run and can change with plan selection or CPU load.

Run the scorecard tests without installing the runtime or any external FFT package.

```sh
python -m unittest discover -s benchmarks
```

## Plot speedups by transform length

Install Matplotlib 3.6 or newer to regenerate the standalone figure. The plot uses the same input checks and per-case ratios as the report. Omit `--with-inverse` for a forward-only run.

```sh
python benchmarks/plot.py "$run" --with-inverse --output "$run/speedup.png"
```

A point at 2× took half as long as the fastest reference for that case. Orange crosses mark every tie or slowdown. Several formats and batch sizes can share the same transform length. Use the loss table in the report to identify individual cases.

## SciPy and PyTorch CPU operations

The adapter benchmark needs the Python package, SciPy and CPU PyTorch. It checks the shape, dtype, relative L2 error and native execution of each case before timing. It covers all 18 Fourier names per host, the cosine and sine bases and their inverses, logarithmic Hankel transforms, explicit audio frame lengths and signal workloads. Setup, plan creation and the first calls happen outside the timed blocks. The timed operation includes dispatch, allocation and output conversion.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install -Ccmake.define.WTFFT_TUNE_NATIVE=ON '.[scipy,torch]'
taskset -c 3 python benchmarks/operators.py --check
taskset -c 3 python benchmarks/operators.py --samples blocks.csv > timings.csv
python benchmarks/report_operators.py timings.csv --samples blocks.csv > report.md
```

Use an available logical CPU. Each case has two warmups followed by 16 paired blocks by default. The order alternates between stock first and adapter first. Both sides use the same number of repetitions per block. Each CSV ratio is the median of the paired adapter times divided by their corresponding stock times. The separate median times can yield a slightly different ratio. Each case has equal weight in the geometric mean. A win requires a ratio below one. The report also separates changes within 5% to show sensitivity to small differences.

Add the same integer `--seed` to both scripts to draw a different set of shapes with explicit axes and alternate normalizations. Pass `--before previous.csv --before-samples previous-blocks.csv` to compare an older build on that grid. The report checks the complete case list and can reconstruct every ratio from the ordered block totals. Keep the same benchmark scripts on both builds. Use a fresh Python process for each build.

## WebAssembly SIMD

The [WebAssembly benchmark guide](wasm) explains how to build isolated modules, record paired Node.js block times and measure incremental server CPU time in a temporary Cloudflare Workers preview.
