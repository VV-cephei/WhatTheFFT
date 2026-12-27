# Reproduce the native comparison

On x86-64 Linux install FFTW3 development headers and both precisions of its shared library, sequential Intel oneMKL with the LP64 interface and the [PocketFFT C++ header](https://github.com/mreineck/pocketfft/tree/2b80f5e8f323e5c5f5aa8f4f579265d9c364728d). Set `MKLROOT` and `POCKETFFT_ROOT`. The benchmark links vendor libraries separately from the runtime. Its executable is for local measurement only.

```sh
# Run all four forward transforms on a free logical CPU.
CPU=3 bash benchmarks/run.sh
# Or check a shorter batch sweep.
KINDS="c128 r32" CPU=3 BATCH=4 CYCLES=1 bash benchmarks/run.sh 64 480 1024 4096
```

Outputs go to `benchmarks/runs` by default. Choose an empty `BENCH_DIR` to retain multiple runs. Change `CPU` to an allowed core on the host. `FFTW_ROOT` optionally specifies a prefix for headers and libraries.

- `c128` and `c64` measure complex double and complex float. `r64` and `r32` measure real double and real float input with a compact complex result.
- All four implementations receive identical, 64-byte aligned, contiguous, out-of-place buffers. One CPU thread, forward sign, scale one. Plans are reused. Planning, allocation by the caller, input generation and verification are excluded from timing. Work inside a library call is timed.
- FFTW uses MEASURE. oneMKL uses a committed sequential DFTI descriptor. PocketFFT uses its public header API with a one-entry plan cache and multithreading disabled. WhatTheFFT uses the shared library. Both C++ compilation paths use local CPU tuning.
- Before timing, compare every implementation with FFTW on impulses, constants and seeded random arrays. Reject changed inputs or excessive relative L2 error. The reported error is the maximum per row over all trials. Agreement with FFTW is a cross-check, not an independent high-precision reference.
- Each cycle includes all 24 execution orders once, shuffled. Three cycles give 72 paired blocks. Repetition count is calibrated from the slowest implementation. Values in `*_ns` are median nanoseconds **per transform**. The `vs_*` columns are median paired WhatTheFFT time divided by competitor time. Below one favors WhatTheFFT. `wins_*` counts individual paired blocks.
- Timing variation and planning choices can flip close results. Rerun on the intended host with its actual shapes and batch sizes.
