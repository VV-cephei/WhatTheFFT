# SciPy and PyTorch CPU calls on a Ryzen 7 3700X

[Measured code](https://github.com/VV-cephei/WhatTheFFT/commit/3c25a5d4dfdb64cb797fcb4602bf0867e03f10dc) · [Previous code](https://github.com/VV-cephei/WhatTheFFT/commit/1ead83ef59ee2c62132f0398ff499a4834c4b957) · [Standard comparison](standard/CHANGES.md) · [Additional comparison](additional/CHANGES.md)

With AVX2 and FMA, WhatTheFFT took **54.35% less time** by geometric mean across 1,712 warm Python calls. It was faster than the stock framework in **1,708 cases (99.77%)**. The 5% sensitivity band puts 1,703 cases over 5% faster, seven within 5% and two over 5% slower. The adapter times include dispatch, output allocation and conversion. There is no claim about total program time.

| Scope | Wins | Time saved | Speedup |
|---|---:|---:|---:|
| Standard grid | 855/856 | 54.30% | 2.19× |
| Additional grid | 853/856 | 54.40% | 2.19× |
| SciPy | 1,197/1,200 | 51.47% | 2.06× |
| PyTorch CPU | 511/512 | 60.45% | 2.53× |

The first two rows and the last two rows describe the same 1,712 cases in different ways. The [standalone and ten-host tests](..) have different workload definitions and counts.

## Four slower cases with AVX2

Each ratio uses the median of paired timings. The two columns in microseconds are separate medians, so their quotient may differ from the paired ratio.

| Host | Call | Shape | Parameter | Stock µs | Adapter µs | Extra time | Blocks won |
|---|---|---|---|---:|---:|---:|---:|
| SciPy | `idctn` | 40×63 | Type I | 37.32 | 42.18 | 9.31% | 0/16 |
| SciPy | `dctn` | 40×63 | Type I | 36.29 | 39.79 | 9.17% | 3/16 |
| PyTorch | `fftn` | 13×15×21 | Backward norm | 47.87 | 53.91 | 3.45% | 7/16 |
| SciPy | `periodogram` | 64,000 | nfft=945 | 123.25 | 124.36 | 1.50% | 7/16 |

All four used single precision with batch one. The PyTorch call belongs to the standard grid.

## Build comparison

Each row compares against the matching stock calls in its own paired run. The previous revision won one more case while saving less time on average. The two builds with AVX2 disabled use the same physical CPU with the 128-bit SSE2 path available. The results measure configuration changes on this machine. They do not predict performance on Arm, another x86 CPU or WebAssembly.

| Build | AVX2 dispatch | Native scheduling | Wins | Time saved | Standard | Additional |
|---|---|---|---:|---:|---|---|
| Previous revision | On | On | 1,709/1,712 | 53.23% | [856/856](standard/baseline/OPERATORS.md) | [853/856](additional/baseline/OPERATORS.md) |
| Measured revision | On | On | 1,708/1,712 | 54.35% | [855/856](standard/native/OPERATORS.md) | [853/856](additional/native/OPERATORS.md) |
| Measured revision | Off | On | 1,343/1,712 | 26.73% | [664/856](standard/narrow/OPERATORS.md) | [679/856](additional/narrow/OPERATORS.md) |
| Measured revision | Off | Off | 1,360/1,712 | 26.99% | [672/856](standard/portable/OPERATORS.md) | [688/856](additional/portable/OPERATORS.md) |

## Reproduce the runs

Use the [benchmark instructions](../../../README.md#scipy-and-pytorch-cpu-operations) with the same [driver](../../../operators.py) and [reporter](../../../report_operators.py) for all builds. Every linked table has a sibling `timings.csv` with every case and a `blocks.csv` with paired nanosecond totals. The report checks these totals against the per-case summaries.

The machine ran Linux x86-64 with GCC 11.4, Python 3.10.12, NumPy 1.26.4, SciPy 1.15.3 and PyTorch 2.11.0+cpu. Each run used a fresh Python process pinned to logical CPU 3 and one worker. Other work shared the workstation. The package and binding were unchanged between the revisions. The binding used the corresponding Release shared library. Build with `-DBUILD_SHARED_LIBS=ON`, `-DWTFFT_SIMD128=ON` and the indicated values of `WTFFT_AVX2` and `WTFFT_TUNE_NATIVE`. The latter changes scheduling with GCC's `-mtune=native`.

The standard grid ran first on the measured and previous revisions. The additional grid followed in the same order. The 128-bit builds ran last, first without native scheduling on the standard and additional grids, then with native scheduling in reverse grid order. The additional seed of 1009100244 is the first eight hexadecimal digits of the measured commit. It changes the data and shapes and requests explicit axes and normalization options.

After two warmups, 16 paired blocks alternate which implementation runs first. Each case has equal weight in the geometric mean. Planning and first-call costs are excluded. To reproduce one of the additional reports from the repository root, with the Python dependencies installed, run

```sh
d=benchmarks/results/3700x-v4/operators/additional/native
python benchmarks/report_operators.py "$d/timings.csv" --samples "$d/blocks.csv" \
  --seed 1009100244 | cmp - "$d/OPERATORS.md"
```

Omit `--seed` for the standard grid. Change `native` to `baseline`, `narrow` or `portable` to audit a different build.
