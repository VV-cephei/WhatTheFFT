# Repeat on the earlier 516 native and 608 host cases

[Per-case results](SCORECARD.md) · [New and lost wins](CHANGES.md) · [Native timings](native) · [Host measurements](hosts)

![Same-case comparison on Ryzen 7 3700X](comparison.png)

This comparison fixes the workloads, CPU and standalone references used by the [second run](../../3700x-v2). The measured source changed from [baee3bc](https://github.com/VV-cephei/WhatTheFFT/commit/baee3bc3dd0fb72c2d516be244eabddb4e56393d) to [f768d59](https://github.com/VV-cephei/WhatTheFFT/commit/f768d59dcac558e23cd1c85c0921135f8048e397). Each repeated native timing uses 72 paired blocks with reusable plans, one worker and unnormalized forward transforms. The references are FFTW 3.3.8 MEASURE, oneMKL 2026.3 sequential LP64 and PocketFFT C++ with a one-entry cache.

| Metric | Earlier | Repeat |
| --- | ---: | ---: |
| Faster than all three native references | 467/516 | 513/516 |
| Geometric mean time saved against the fastest reference per case | 28.0% | 38.8% |
| Faster than the stock host path | 602/608 | 605/608 |
| Host cases slower by more than 5% | 2 | 0 |

The [size list](holdout.csv) had already been used during development. This repeat measures progress on familiar sizes. Use the [fresh-sample report](../SCORECARD.md) to assess generalization to other lengths with FFTW 3.3.10 and both directions. Results from the two samples should stay separate.

The three repeat host losses were between 0.6% and 3.0%. Small differences can change sign on another run. The largest native loss was the single-precision complex FFT at 128 points, 14.1% slower than FFTW. All individual losses appear in [CHANGES.md](CHANGES.md).

## Reproduce

Follow the [third run instructions](../README.md#reproduction) with this directory’s `holdout.csv`, a clean output directory, the [second run reference libraries](../../3700x-v2/README.md) and `KINDS="c128 c64 r64 r32"`. The forward and inverse accuracy files use this same set of lengths. Only the forward direction was timed here. For the host workloads, run the same paired integration checks with this size list. To regenerate the reports from the stored CSVs, run

```sh
results=benchmarks/results
out="$results/3700x-v3/replay"
python benchmarks/report.py "$out" --list-losses --with-accuracy > "$out/SCORECARD.md"
python benchmarks/compare_runs.py "$results/3700x-v2" "$out" --figure "$out/comparison.png" > "$out/CHANGES.md"
```
