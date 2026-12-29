# Fourth Ryzen 7 3700X run

[Source under test](https://github.com/VV-cephei/WhatTheFFT/commit/3c25a5d4dfdb64cb797fcb4602bf0867e03f10dc) · [Full scorecard](SCORECARD.md) · [Native measurements](native) · [Host measurements](hosts) · [Sampled lengths](holdout.csv)

WhatTheFFT ran faster than the fastest reference in **1,005 of 1,032** standalone cases. The geometric mean time saving was **37.55%**. The 27 losses include 15 slowdowns over 5%. The largest relative losses were single-precision transforms of length 261 at batch eight. [Every standalone loss](SCORECARD.md#standalone-ties-and-losses) is included.

| Reference | Faster cases | Time saved |
|---|---:|---:|
| FFTW 3.3.10 MEASURE | 1,012 / 1,032 | 48.40% |
| Intel oneMKL 2026.3 | 1,032 / 1,032 | 60.71% |
| PocketFFT with one cached plan | 1,025 / 1,032 | 65.56% |
| Fastest per case | 1,005 / 1,032 | 37.55% |

![Standalone speedup by length in both directions](speedup.png)

## How well do the results generalize?

The [selection script](../../holdout.py) draws two lengths in each of 30 groups defined by factor family and size. The six families include primes, products with large factors and four classes of smooth numbers. Each of the 60 lengths runs in both directions and both precisions, with real and complex data. The 36 lengths under 16,384 also run at batch eight. This grid gives difficult lengths more weight than many applications would.

The code was frozen before selecting the lengths. The seed is the first eight hexadecimal digits of the source commit. Previously published samples were excluded. Two development lists were avoided wherever there were enough choices. Six lengths had to be reused in the most constrained groups. Those lengths were 525, 540, 567, 576, 1125 and 3645. The following breakdown separates all 96 cases at these lengths from cases drawn outside the recorded lists.

| Part of the grid | Faster than every reference | Time saved against fastest |
|---|---:|---:|
| Standard | 259 / 264 | 28.44% |
| 54 lengths outside the lists | 650 / 672 | 40.61% |
| 6 revisited development lengths | 96 / 96 | 38.99% |

Use Python 3.10 or later from the repository root to check the draw.

```sh
out=benchmarks/results/3700x-v4
python benchmarks/holdout.py --seed 1009100244 \
  --exclude benchmarks/results/3700x-v1/holdout.csv \
  --exclude benchmarks/results/3700x-v3/holdout.csv \
  --prefer-unseen benchmarks/extra_lengths.csv \
  --prefer-unseen benchmarks/extra_lengths_v4.csv | cmp - "$out/holdout.csv"
```

The [third run](../3700x-v3) used different lengths. A change in the headline win rate between runs includes this change in workload. Use identical lengths and reference versions for a direct comparison between revisions.

## Host workloads

A [separate SciPy and PyTorch benchmark](operators) covers 1,712 calls per build, with paired block times for the previous revision and three configurations of this revision.

The [ten opt-in integrations](../../../integrations) won **600 of 608** comparisons with the corresponding stock path. Execution took over 5% less time in 591 cases, was within 5% in ten and took over 5% longer in seven. The [eight losses](SCORECARD.md#host-ties-and-losses) include four SciPy operations, two Blender ocean cases, a two-rank LAMMPS simulation and a 2D OpenCV transform. SciPy's 2048-point STFT took 46.8% longer in this run.

Each integration measures a specific operation. Standard and additional workloads together give OpenCV 192 cases and FFmpeg six. These counts cannot predict the speedup of a whole application. See the [per-project breakdown](SCORECARD.md#project-workloads) and the individual host guides for workload and timing boundaries.

- CPython 3.10 used NumPy 1.26.4, SciPy 1.15.3 and PyTorch 2.11.0+cpu. The Python adapter and native probes used the same WhatTheFFT library as the standalone tests.
- Native comparisons include JUCE's Linux fallback, OpenCV without IPP or OpenCL, Blender's synchronous one-worker ocean harness and FLINT's approximate d1c DFT. FLINT uses an explicit mixed-radix plan when automatic planning declines a length. Exact integer and polynomial routines are outside the test.
- Six projects use the twelve additional lengths below 1,024. FFmpeg times audio filters with a second sample rate and impulse. LAMMPS measures loop time on several PPPM grids. JUCE and Audacity keep their power-of-two inputs.

## Measurement conditions

The workstation ran Linux x86-64 on an AMD Ryzen 7 3700X. GCC 11.4 built the library in Release mode with `WTFFT_TUNE_NATIVE=ON` and runtime AVX2/FMA dispatch. Timed suites ran sequentially on logical CPU 3. Open MPI controlled placement for the two-rank simulation. Other cores shared the machine. Load, memory alignment and FFTW planning can affect close results.

Each standalone case used one worker, reusable plans, unnormalized transforms and out-of-place buffers. Inverse real plans preserve their compact input. Three shuffled cycles through all 24 possible call orders give 72 paired timing blocks. Each reference ratio is the median of paired WhatTheFFT / reference execution times. The fastest-reference comparison uses the largest of the three ratios. A ratio under one counts as faster. Time saved is one minus the geometric mean of ratios with equal weight per case.

The references were FFTW 3.3.10 MEASURE with AVX2 available, Intel oneMKL 2026.3 sequential LP64 and PocketFFT C++ commit `2b80f5e8f323e5c5f5aa8f4f579265d9c364728d` with one cached plan. All 24 timing files include the compiler, library hashes and reference versions. Separate [forward](accuracy.csv) and [inverse](accuracy-inverse.csv) measurements use an 80-digit direct DFT for small inputs and extended precision for larger inputs. See the [numerical summary](SCORECARD.md#independent-accuracy-checks).

## Reproduction

Install the reference libraries using the [benchmark guide](../../README.md). From the repository root, select a free logical CPU and a prefix containing FFTW 3.3.10 development files.

```sh
out="$PWD/benchmarks/results/3700x-v4"
run="$PWD/build/reproduce-v4"
mkdir -p "$run"
git worktree add --detach "$run/source" 3c25a5d4dfdb64cb797fcb4602bf0867e03f10dc
(
  cd "$run/source"
  export KINDS="c128 c64 r64 r32 ic128 ic64 ir64 ir32"
  REPLAY="$out/holdout.csv" CPU=3 BENCH_DIR="$run/native" bash benchmarks/suite.sh
  cp "$run/native/holdout.csv" "$run/"
)
```

Use the same worktree and lengths for the [accuracy measurements](../../README.md#check-both-signs-and-compare-revisions) and [host builds](../../../integrations#validate-all-ten). Install the package in a clean environment with `CMAKE_ARGS="-DWTFFT_TUNE_NATIVE=ON" python -m pip install "$run/source"`. Supply `--holdout "$run/holdout.csv"` to the host runner.

Regenerate the report and plot from the saved CSVs in the main checkout.

```sh
out=benchmarks/results/3700x-v4
python benchmarks/report.py "$out" --with-inverse --with-accuracy --list-losses > "$out/SCORECARD.md"
python benchmarks/plot.py "$out" --with-inverse --output "$out/speedup.png"
```

The [WebAssembly results](wasm) compare the same source with FFTW and PocketFFT under Node.js on this Ryzen CPU.
