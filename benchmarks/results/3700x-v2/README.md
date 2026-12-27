# Second Ryzen 7 3700X run

[Scorecard](SCORECARD.md) · [New wins, lost wins and slow cases](CHANGES.md) · [Native timings](native) · [Host timings](hosts) · [Lengths](holdout.csv) · [Forward errors](accuracy.csv) · [Inverse errors](accuracy-inverse.csv)

![Comparison with the first build on identical workloads](comparison.png)

The [tested revision](https://github.com/VV-cephei/WhatTheFFT/commit/baee3bc3dd0fb72c2d516be244eabddb4e56393d) won **602 of 608 host comparisons** and beat all three native libraries in **467 of 516 standalone cases**. The [earlier run](../3700x-v1) won 552 and 320, respectively. These are the same workloads, including cases used to develop this revision. This replay measures regressions and gains on known inputs. A separate draw is needed to estimate performance on unseen lengths.

## What changed

The new build processes independent real rows in SIMD groups, separates real and imaginary vectors for more mixed lengths, and uses smaller convolutions for some prime and odd-real transforms. It can also decompose a composite length before using convolution for the remaining factors. Python gained a shorter path for natural contiguous shapes. The native entry point computes alignment and count limits during planning.

The two host losses over 5% both came from 17 rows of 675 real single-precision values in OpenCV. The adapter used a shape of `(1, 675)`. Only rank-one plans used the batched path in this build. The four remaining losses were within 5%. The standalone grid also includes difficult single and batched transforms. See the [loss table](CHANGES.md) for exact cases.

## Measurement conditions

- The code for the native and Python tests came from commit `baee3bc3dd0fb72c2d516be244eabddb4e56393d`. The CPython extension and the native host probes loaded the same shared library. Its SHA-256 appears in each standalone CSV. The original sampling seed is 569506105.
- Linux x86-64, AMD Ryzen 7 3700X, GCC 11.4, CMake Release, local instruction scheduling and runtime AVX2/FMA dispatch. Timing suites ran sequentially, pinned to logical CPU 3, on a shared workstation. Open MPI controls placement for two ranks. Background activity and planning choices can affect close comparisons.
- The standalone tests compare one-worker, forward, unnormalized transforms with reusable plans. References were FFTW 3.3.8 SSE2/AVX with MEASURE, Intel oneMKL 2026.3 sequential LP64, and PocketFFT C++ commit `2b80f5e8f323e5c5f5aa8f4f579265d9c364728d` with a one-entry plan cache. Each case has 72 balanced timing blocks and 5 or 16 numerical checks.
- The [ten host integrations](../../../integrations) retain the original test scope and timing boundaries. Python 3.10.12 used NumPy 1.26.4, SciPy 1.15.3 and PyTorch 2.11.0+cpu. The eager CPU path is opt-in. Native comparisons include JUCE's fallback, OpenCV without IPP or OpenCL, a synchronous Blender ocean harness built with GCC 15.2 and FLINT's approximate d1c transforms. Exact arithmetic is outside this comparison. FLINT used an explicit mixed-radix plan when automatic planning declined a length. See the CSV planner column.
- The [AVTX checks](hosts/standard/avtx-candidate.txt) passed all 216 candidate cases. The [stock build](hosts/standard/avtx-stock.txt) reported four unsupported 978-point real transforms. Those checks contribute no timing wins. Host workloads measure the operations described in each integration guide. Overall case counts give projects with more cases more weight.

## Accuracy and tests

Independent forward and normalized inverse tests each covered 784 combinations. The reference used an 80-decimal-digit direct DFT at small sizes and SciPy extended precision with a 64-bit significand for the larger sweep. The inverse tests used independently generated complex inputs. Values below are rounded up.

| Direction | Worst relative L2, single | Worst relative L2, double |
|---|---:|---:|
| Forward | 3.09 × 10⁻⁷ | 9.03 × 10⁻¹⁶ |
| Inverse | 3.10 × 10⁻⁷ | 8.90 × 10⁻¹⁶ |

The optimized ABI sweep verified 19,888 cases through 2²² and the portable build verified 19,864 through 2¹⁹. The AddressSanitizer and UndefinedBehaviorSanitizer build passed 19,856 through 2¹⁸. Every case ran both in place and out of place. All three native test programs and 337 Python tests passed.

## Reproduction

Use the [benchmark guide](../../README.md) and the [host guide](../../../integrations) to replay the saved lengths with the tested source revision. The inverse accuracy option and comparison report are included with these results. From the repository root, regenerate both reports using Python 3.10 or later. The optional figure requires Matplotlib.

```sh
out=benchmarks/results/3700x-v2
python benchmarks/report.py "$out" > "$out/SCORECARD.md"
python benchmarks/compare_runs.py benchmarks/results/3700x-v1 "$out" \
  --figure "$out/comparison.png" > "$out/CHANGES.md"
```
