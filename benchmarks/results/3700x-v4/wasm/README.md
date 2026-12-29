# WebAssembly SIMD on the Ryzen 7 3700X

[Measured source](https://github.com/VV-cephei/WhatTheFFT/commit/3c25a5d4dfdb64cb797fcb4602bf0867e03f10dc) · [Case ratios](node-ratios.csv) · [First run](blocks1.csv) · [Second run](blocks2.csv) · [Third run](blocks3.csv)

WhatTheFFT beat the fastest competing WebAssembly engine in **39 of 48 cases** and took **21.61% less time** by geometric mean. These measurements use Node.js 26.8.1 on Linux, pinned to logical CPU 7. They cover repeated single transforms with warm plans. Cloudflare and native CPU results are separate experiments.

| Reference | Cases won | Time saved |
|---|---:|---:|
| FFTW 3.3.10 MEASURE | 40/48 | 22.49% |
| FFTW 3.3.10 ESTIMATE | 47/48 | 36.81% |
| PocketFFT | 48/48 | 69.53% |
| Fastest of these three per case | 39/48 | 21.61% |
| Previous WhatTheFFT build | 48/48 | 55.95% |

Each run has 40 randomized, paired blocks per case. The CSVs contain all 5,760 block totals for each engine. The reporter takes the median of paired ratios within each run and the median across three runs. For each case it uses the largest ratio against the three competitors. The previous build is a separate control. Close results can change with planning and system load.

Use the [WebAssembly build instructions](../../../wasm) with Emscripten 4.0.23. Set `SOURCE_DIR` to a checkout of `3c25a5d4dfdb64cb797fcb4602bf0867e03f10dc` and `BASELINE_DIR` to a checkout of `1ead83ef59ee2c62132f0398ff499a4834c4b957`. Add `--baseline` after `node "$bench/node.cjs"` for all three runs.

To reproduce the report from the repository root, run

```sh
out=benchmarks/results/3700x-v4/wasm
python benchmarks/wasm/report.py node "$out"/blocks{1,2,3}.csv --output "$out/node-ratios.csv"
```
