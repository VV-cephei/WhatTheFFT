"""Adapt the FFTW 3.3.10 SSE2 source configuration to the target Wasm ISA.

Run only on an extracted, checksum-verified private copy.
"""

from pathlib import Path
import sys


def replace(file, old, new):
    path = Path(sys.argv[1]) / file
    source = path.read_text()
    if source.count(old) != 1:
        raise ValueError(f"expected exactly one match in {file}")
    path.write_text(source.replace(old, new))


if sys.argv[2] == "simd":
    replace(
        "simd-support/sse2.c",
        "# if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)",
        "# if defined(__wasm_simd128__) || defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)",
    )
    replace(
        "simd-support/simd-sse2.h",
        """     V var;
     (void)aligned_like; /* UNUSED */
#  ifdef __GNUC__""",
        """     V var = _mm_setzero_ps();
     (void)aligned_like; /* UNUSED */
#  if defined(__GNUC__) && !defined(__wasm_simd128__)""",
    )
elif sys.argv[2] == "measure":
    # FFTW's planner needs an advancing clock. This build runs in Node.
    replace(
        "kernel/timer.c",
        '#  include "cycle.h"',
        """#if defined(__wasm__)
#include <time.h>
typedef double ticks;
static inline double getticks(void) {struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return 1.0e9*t.tv_sec+t.tv_nsec;}
static inline double elapsed(double end,double begin){return end-begin;}
#define HAVE_TICK_COUNTER
#define TIME_MIN 10000.0
#else
#  include "cycle.h"
#endif""",
    )
else:
    raise ValueError("choose simd or measure")
