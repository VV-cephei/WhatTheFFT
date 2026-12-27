# FLINT approximate complex DFT

Use the [companion C header](whatthefft_gr.h) at the call site. FLINT needs no source patch. The [paired build](..) expects `FLINT_PREFIX` to point to an installation from the pinned development checkout with GMP and MPFR headers available. For instance, from that checkout after installing its build prerequisites, run

```sh
export FLINT_PREFIX="$PWD/build-install"
./bootstrap.sh
./configure --prefix="$FLINT_PREFIX" --disable-static CFLAGS="-O3 -march=native -ffp-contract=off"
make -j4
make install
```

The wrapper replaces initialization, application and cleanup of a precomputed DFT through `wtfft_gr_init`, `wtfft_gr_apply` and `wtfft_gr_clear`. See [probe.c](probe.c) for a complete caller. Use one plan per worker and keep the FLINT context alive until cleanup. Use the original calls to roll back.

Only ordinary [d1c approximate complex doubles](https://github.com/flintlib/flint/blob/a3fa7903be705bb7b54962c4e1940d8faab849ea/src/dfloat.h) with default roots, algorithm AUTO and flags zero are eligible. The benchmark includes conversion costs and compares both directions. If FLINT's automatic planner declines a length, the probe records the explicitly selected mixed-radix reference in the planner column. Both sides reuse their plans. Exact rings, interval or higher-precision contexts and non-default modes stay with FLINT. These results do not measure [fft_small](https://github.com/flintlib/flint/blob/a3fa7903be705bb7b54962c4e1940d8faab849ea/src/fft_small.h), exact multiplication or polynomial arithmetic.
