# WebAssembly SIMD benchmarks

Compare WhatTheFFT, PocketFFT and FFTW on the same Node.js runtime or in a temporary Cloudflare Workers preview. Each engine has its own WebAssembly module, plan and buffers. The [48 fixed cases](cases.txt) include both directions, real and complex inputs, both precisions, powers of two, mixed factors and primes. These are single transforms with warm plans. Neither benchmark measures request latency.

## Compile locally

Use Linux, Python 3 with NumPy, Emscripten 4.0.23 and Node.js 26.8.1. Activate the Emscripten environment first. Set `POCKETFFT_ROOT` to the absolute path of the [PocketFFT C++ checkout](https://github.com/mreineck/pocketfft/tree/2b80f5e8f323e5c5f5aa8f4f579265d9c364728d) and `FFTW_TARBALL` to the absolute path of a local `fftw-3.3.10.tar.gz` source archive. The [build script](build.sh) checks both inputs by SHA-256. Use a new build directory outside your checkout.

```sh
bench="$PWD/benchmarks/wasm"
umask 077
run=$(mktemp -d)
bash "$bench/build.sh" "$run/modules"
```

By default this compiles the current source tree. To reproduce a particular revision, set `SOURCE_DIR` to an absolute path to that checkout. For an additional WhatTheFFT control, set `BASELINE_DIR` before building and pass `--baseline` to the Node runner.

All modules use optimization level 3, link-time optimization, 128-bit SIMD and disabled floating-point contraction. PocketFFT caches one plan. The [FFTW build helper](patch_fftw.py) enables the SSE2 intrinsics that Emscripten translates to WebAssembly SIMD and skips x86 inline assembly. The MEASURE build uses the WASI monotonic clock. The Workers preview only uses ESTIMATE because the clock available inside a request cannot time FFTW planning trials. FFTW, PocketFFT and their generated modules retain their own license conditions. They are optional test dependencies, separate from WhatTheFFT.

The C++ wrappers initialize equivalent deterministic inputs, use separate input and output arrays and normalize inverse results by 1/N. The FFTW inverse includes an explicit scaling pass. The FFTW plans preserve the input. The reported time excludes setup and initial compilation. Each invocation checks an output sample. The native library has separate [numerical tests](../../tests).

## Node.js

From the build directory run the same input list three times. Choose an available logical CPU and set the same affinity for all engines.

```sh
cd "$run/modules"
for i in 1 2 3; do
    taskset -c 7 env WORK=146000 ITERS=40 SEED=$((345122+i)) \
        node "$bench/node.cjs" < "$bench/cases.txt" > "blocks$i.csv"
done
python "$bench/report.py" node blocks1.csv blocks2.csv blocks3.csv --output ratios.csv
```

The Node runner loads each module once. Each case warms up for four blocks after planning. It shuffles the order of the engines and reverses the order for the following block. All engines execute the same number of transforms per block. The files contain the per-engine block totals in nanoseconds and the order as zero-based engine indices in CSV column order.

For each competitor the [reporter](report.py) divides the WhatTheFFT block time by the competitor time, takes the median within each run and then the median across runs. The fastest reference per case is the largest of the ratios to FFTW MEASURE, FFTW ESTIMATE and PocketFFT. A ratio below one is a win. The optional baseline is reported separately. Time saved is one minus the geometric mean of ratios, giving each case equal weight.

## Cloudflare Workers preview

This optional test needs a Cloudflare account, remote preview access and Wrangler 4.177.0. Authenticate with Wrangler in a private shell. Remote previews upload the benchmark modules and consume account resources. The full run makes about 4,320 requests plus retries and normally takes about 85 minutes. Use only the preview subcommand and keep local listeners on loopback. No production route or deployment is needed.

From the same shell as above, start a dedicated preview. Keep the private directory outside Git.

```sh
mkdir "$run/preview"
cd "$run/preview"
cp "$bench/worker/worker.js" "$bench/worker/wrangler.toml" .
cp "$run/modules/"{whatthefft,pocketfft,estimate}.wasm .
touch bench.trace
TRACE_FILE="$PWD/bench.trace" WRANGLER_SEND_METRICS=false \
  NODE_OPTIONS="--require=$bench/worker/capture.cjs" \
  wrangler dev --remote --ip 127.0.0.1 --port 18789 \
  --inspector-ip 127.0.0.1 --inspector-port 18790 \
  --show-interactive-dev-session=false
```

The [capture helper](worker/capture.cjs) observes Wrangler's preview log renderer in that process only. It keeps a numerical test label, the outcome and the server CPU counter. It depends on the pinned Wrangler log format. The tool stops if timing records are unavailable. This test does not replace server counters with wall-clock request duration.

In a second shell, set `bench` to the absolute path of this directory and change into the preview directory created above.

```sh
umask 077
python "$bench/worker/sample.py" bench.trace run 12 < "$bench/cases.txt"
python "$bench/report.py" collect bench.trace run.jsonl worker-blocks.csv
python "$bench/report.py" worker worker-blocks.csv worker-cases.csv
```

Allow the last timing event to arrive before collecting the data. Stop the preview with Ctrl+C. Only share the numeric CSVs. Keep Wrangler logs, traces, request files, configuration, compiled modules and credentials private.

### How the Worker estimate works

- Plan and calibrate with 18 requests per case. Choose a high repetition count for each engine targeting roughly six milliseconds of CPU. A low request does about one fifth as many transforms.
- Each block pairs the high and low requests for all three engines, in randomized order followed by the reverse order in the next block. A small common jitter helps sample the millisecond counter at different offsets. If a plan changes or the isolate marker changes, repeat the whole six-request block.
- For each engine subtract the low CPU counter from the high one, then divide by the difference in repetitions. This estimates incremental warm CPU time, with fixed request overhead largely canceled. Keep individual zero and negative differences. Use the mean of the resulting slopes per case.
- Divide the WhatTheFFT mean by each reference mean. For the fastest comparison use the smaller of the reference means in each case. Compute a 95% percentile interval from 20,000 paired bootstrap resamples of the blocks within each case. Each resample selects its own fastest reference. The grid is fixed.
- Only complete blocks from the final warmed attempt are counted. The report requires at least ten blocks per case and a single ingress code. The usual target is twelve blocks for each of 48 cases.

Workers supply a location code and CPU counters. They hide the processor model and clock speed. The intervals quantify repeated measurements on this grid. They do not capture uncertainty about other machines, sizes or regions. Results on Node and Workers are separate comparisons with different timing sources and available planners.

See the [three local Node.js runs](../results/3700x-v4/wasm) for measured ratios and paired block totals on a Ryzen 7 3700X.
