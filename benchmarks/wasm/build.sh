#!/usr/bin/env bash
# Compile the four engines separately. Do not link any into the others.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=${SOURCE_DIR:-$(cd "$here/../.." && pwd)}
src=$(realpath "$src")
out=${1:?usage: build.sh EMPTY_OUTPUT_DIRECTORY}
mkdir -p "$out"
cd "$out"
if [[ -e fftw-3.3.10 || -e fftw || -e fftwf || -e whatthefft.wasm ]]; then
    echo "Choose a fresh build directory" >&2
    exit 1
fi
: "${POCKETFFT_ROOT:?set POCKETFFT_ROOT to the PocketFFT checkout}"
: "${FFTW_TARBALL:?set FFTW_TARBALL to an absolute path to fftw-3.3.10.tar.gz}"
printf '%s  %s\n' 56c932549852cddcfafdab3820b0200c7742675be92179e59e6215b340e26467 "$FFTW_TARBALL" | sha256sum -c -
printf '%s  %s\n' c24d4e4ad1bc3a4b58fe658b90f3675588d5cb73787fb728e439fa1135c1fe5d "$POCKETFFT_ROOT/pocketfft_hdronly.h" | sha256sum -c -
flags=(-O3 -std=c++17 -ffp-contract=off -fno-rtti -DNDEBUG -msimd128 -flto
       --no-entry -sSTANDALONE_WASM=1 -sEXPORTED_FUNCTIONS='["_setup","_loops"]'
       -sFILESYSTEM=0 -sINITIAL_MEMORY=33554432)
compile_wtfft() {
    em++ "$here/whatthefft.cpp" "$1/src/api.cpp" -I"$1/include" -I"$1/src" \
        -DWTFFT_BUILD "${flags[@]}" -o "$2.wasm"
}
compile_wtfft "$src" whatthefft
if [[ -n ${BASELINE_DIR:-} ]]; then compile_wtfft "$BASELINE_DIR" baseline; fi
em++ "$here/pocketfft.cpp" -I"$POCKETFFT_ROOT" "${flags[@]}" -msse2 -o pocketfft.wasm

tar xzf "$FFTW_TARBALL"
python3 "$here/patch_fftw.py" fftw-3.3.10 simd
mkdir fftw fftwf
for target in fftw fftwf; do
    extra=()
    if [[ $target == fftwf ]]; then extra=(--enable-float); fi
    (cd "$target"
     CFLAGS='-O3 -ffp-contract=off -fno-math-errno -msimd128 -msse2 -flto -DNDEBUG' \
        emconfigure ../fftw-3.3.10/configure --host=wasm32-unknown-none --enable-sse2 \
        --disable-threads --disable-fortran --disable-doc --disable-shared \
        --disable-dependency-tracking --enable-static "${extra[@]}" > configure.log
     emmake make -j"${JOBS:-2}" > build.log)
done
link_fftw() {
    em++ "$here/fftw.cpp" -Ifftw-3.3.10/api "${flags[@]}" -msse2 "${@:2}" \
        fftw/.libs/libfftw3.a fftwf/.libs/libfftw3f.a -o "$1.wasm"
}
link_fftw estimate
python3 "$here/patch_fftw.py" fftw-3.3.10 measure
for target in fftw fftwf; do
    (cd "$target" && emmake make -j"${JOBS:-2}" > rebuild.log)
done
link_fftw measure -DMEASURE
sha256sum ./*.wasm
