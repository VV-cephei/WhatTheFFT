#!/usr/bin/env bash
# Linux x86-64, GCC or Clang. All vendors are optional build-time references.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${MKLROOT:?Set MKLROOT to the oneMKL prefix with include and lib}"
: "${POCKETFFT_ROOT:?Set POCKETFFT_ROOT to the PocketFFT C++ include directory}"
cpu=${CPU:-0}
batch=${BATCH:-1}
cycles=${CYCLES:-3}
dir=${BENCH_DIR:-benchmarks/runs}
cxx=${CXX:-g++}
mkdir -p "$dir"
dir=$(realpath "$dir")
lib=$MKLROOT/lib
if [[ -d "$lib/intel64" ]]; then lib=$lib/intel64; fi
include=$(realpath "$POCKETFFT_ROOT")
cmake -S . -B "$dir/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
      -DWTFFT_TUNE_NATIVE=ON -DCMAKE_CXX_COMPILER="$cxx"
cmake --build "$dir/build" --parallel
fftw_flags=()
if [[ -n ${FFTW_ROOT:-} ]]; then
    fftw_flags+=("-I$FFTW_ROOT/include" "-L$FFTW_ROOT/lib")
fi
"$cxx" -std=c++17 -Wall -Wextra -O3 -funroll-loops -march=native -ffp-contract=off \
    -Iinclude -I"$MKLROOT/include" -I"$include" "${fftw_flags[@]}" benchmarks/compare.cpp \
    -L"$dir/build" -lwhatthefft -l:libfftw3.so.3 -l:libfftw3f.so.3 \
    -L"$lib" -Wl,--no-as-needed -l:libmkl_intel_lp64.so.3 \
    -l:libmkl_sequential.so.3 -l:libmkl_core.so.3 -lpthread -ldl -o "$dir/compare"
export LD_LIBRARY_PATH="$dir/build:$lib${FFTW_ROOT:+:$FFTW_ROOT/lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
lengths=("$@")
if ((${#lengths[@]}==0)); then
    for ((i=4;i<=22;++i)); do lengths+=("$((1<<i))"); done
    lengths+=(96 240 480 960 1000 1200 1536 3072 4800 11025 44100 48000 96000 1000000)
fi
for kind in ${KINDS:-c128 c64 r64 r32}; do
    file="$dir/$kind-b$batch.csv"
    {
        echo "# $("$cxx" --version | head -1)"
        echo "# CPU $cpu $(lscpu | sed -n 's/^Model name: *//p')"
        echo "# WhatTheFFT $(git rev-parse HEAD 2>/dev/null || echo unknown)"
        echo "# PocketFFT $(git -C "$include" rev-parse HEAD 2>/dev/null || echo unknown)"
        echo "# $(sha256sum "$dir/build/libwhatthefft.so" | cut -d' ' -f1) libwhatthefft.so"
        echo "# $(sha256sum "$include/pocketfft_hdronly.h" | cut -d' ' -f1) pocketfft_hdronly.h"
        taskset -c "$cpu" "$dir/compare" "$kind" "$batch" "$cycles" "${lengths[@]}"
    } | tee "$file"
done
