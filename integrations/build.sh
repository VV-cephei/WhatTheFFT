#!/usr/bin/env bash
# Build paired Linux CPU probes. This script never applies patches or installs
# into an upstream checkout. Use a separate output directory for each host.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
host=${1:?Usage: build.sh HOST CHECKOUT OUTPUT WHATTHEFFT_PREFIX}
src=$(realpath "${2:?upstream checkout}")
out=$(realpath -m "${3:?output folder for this host}")
prefix=$(realpath "${4:?WhatTheFFT installation prefix}")
jobs=${JOBS:-4}
cxx=${CXX:-c++}
cc=${CC:-cc}
lib="$prefix/lib"
if [[ ! -f "$lib/libwhatthefft.so" ]]; then
    echo "Install a shared WhatTheFFT build with -DCMAKE_INSTALL_LIBDIR=lib first" >&2
    exit 2
fi
if [[ -f "$here/$host/opt-in.patch" ]]; then
    git -C "$src" apply --reverse --check --whitespace=nowarn "$here/$host/opt-in.patch" ||
        { echo "Apply the opt-in patch first with prepare.py $host" >&2; exit 2; }
fi
export PKG_CONFIG_PATH="$lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CMAKE_PREFIX_PATH="$prefix${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
wtfft=(-I"$prefix/include" -L"$lib" -Wl,-rpath,"$lib" -lwhatthefft)
if [[ "$host" == ffmpeg ]]; then
    bash "$here/ffmpeg/build.sh" "$src" "$out"
fi
for variant in stock opt; do
    b="$out/$variant"
    enabled=OFF
    extra=()
    if [[ "$variant" == opt ]]; then enabled=ON; fi
    mkdir -p "$b"
    cfg=(-B "$b" -DCMAKE_BUILD_TYPE=Release)
    case "$host" in
        ffmpeg)
            mkdir -p "$b/avtx"
            [[ $enabled == ON ]] && extra+=(--enable-libwhatthefft)
            (cd "$b/avtx"
             "$src/configure" --disable-all --disable-autodetect --disable-debug \
                 --enable-shared --disable-static --enable-avutil --disable-doc \
                 --disable-programs "${extra[@]}"
             make -j"$jobs" libavutil/libavutil.so)
            ;;
        lammps)
            if [[ $enabled == ON ]]; then
                extra+=(-DFFT=WHATTHEFFT)
            else
                extra+=(-DFFT=FFTW3 -DFFT_FFTW_THREADS=OFF)
            fi
            cmake -S "$src/cmake" "${cfg[@]}" -DPKG_KSPACE=ON -DPKG_MOLECULE=ON \
                -DBUILD_MPI=ON -DBUILD_OMP=OFF -DBUILD_TOOLS=OFF -DBUILD_SHARED_LIBS=OFF \
                -DCMAKE_CXX_STANDARD=17 "${extra[@]}"
            cmake --build "$b" --target lmp -j"$jobs"
            ;;
        gnuradio)
            cmake -S "$src" "${cfg[@]}" -DCMAKE_CXX_STANDARD=17 -DENABLE_DEFAULT=OFF \
                -DENABLE_GNURADIO_RUNTIME=ON -DENABLE_GR_BLOCKS=ON -DENABLE_GR_FFT=ON \
                -DGR_FFT_WHATTHEFFT="$enabled" -DENABLE_TESTING=OFF -DENABLE_PYTHON=OFF \
                -DENABLE_GRC=OFF -DENABLE_DOXYGEN=OFF -DENABLE_GR_CTRLPORT=OFF \
                -DENABLE_GNURADIO_EXAMPLES=OFF
            cmake --build "$b" --target gnuradio-fft -j"$jobs"
            ld="$b/gr-fft/lib:$b/gnuradio-runtime/lib:$b/gnuradio-runtime/lib/pmt"
            LD_LIBRARY_PATH="$ld:$LD_LIBRARY_PATH" "$cxx" -std=c++17 -O3 \
                -DFMT_SHARED -DSPDLOG_SHARED_LIB -DSPDLOG_COMPILED_LIB -DSPDLOG_FMT_EXTERNAL \
                -I"$src/gr-fft/include" -I"$src/gnuradio-runtime/include" \
                -I"$b/gnuradio-runtime/include" "$here/gnuradio/probe.cpp" -o "$b/probe" \
                -L"$b/gr-fft/lib" -lgnuradio-fft -L"$b/gnuradio-runtime/lib" \
                -lgnuradio-runtime -lfmt -lspdlog -lvolk -pthread
            mkdir -p "$b/home/.cache/gnuradio"
            {
                echo '#!/usr/bin/env bash'
                printf 'export HOME=%q XDG_CACHE_HOME=%q\n' "$b/home" "$b/home/.cache"
                printf 'export LD_LIBRARY_PATH=%q:${LD_LIBRARY_PATH:-}\n' "$ld:$lib"
                printf 'exec %q\n' "$b/probe"
            } > "$b/run"
            chmod +x "$b/run"
            ;;
        opencv)
            if [[ $enabled == ON ]]; then
                extra+=(-DOpenCV_HAL=WhatTheFFTHAL -DWhatTheFFTHAL_DIR="$here/opencv")
            fi
            cmake -S "$src" "${cfg[@]}" -DBUILD_LIST=core -DBUILD_SHARED_LIBS=ON \
                -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF \
                -DBUILD_DOCS=OFF -DBUILD_opencv_apps=OFF -DBUILD_opencv_python3=OFF \
                -DWITH_OPENCL=OFF -DWITH_IPP=OFF -DWITH_EIGEN=OFF -DWITH_FFMPEG=OFF \
                -DWITH_GTK=OFF -DWITH_VTK=OFF -DWITH_ADE=OFF -DWITH_OPENEXR=OFF \
                -DWITH_ITT=OFF -DWITH_LAPACK=OFF -DCPU_BASELINE=SSE3 -DCPU_DISPATCH=AVX2 \
                -DOPENCV_DOWNLOAD_PATH="$out/cache" "${extra[@]}"
            cmake --build "$b" --target opencv_core -j"$jobs"
            "$cxx" -O3 -std=c++17 -DNDEBUG -I"$src/modules/core/include" -I"$b" \
                "$here/opencv/probe.cpp" -L"$b/lib" -Wl,-rpath,"$b/lib" \
                -Wl,-rpath,"$lib" -lopencv_core -o "$b/probe"
            ;;
        juce)
            cmake -S "$here/juce" "${cfg[@]}" -DJUCE_DIR="$src" \
                -DCMAKE_CXX_FLAGS="${JUCE_FLAGS:--march=native -fcx-limited-range -ffp-contract=fast}" \
                -DUSE_WHATTHEFFT="$enabled"
            cmake --build "$b" -j"$jobs"
            ;;
        audacity)
            au="$src/au3/libraries"
            wx=${WX_CONFIG:-wx-config}
            cflags=$("$wx" --cxxflags base)
            libs=$("$wx" --libs base)
            read -ra wxflags <<<"$cflags"
            read -ra wxlibs <<<"$libs"
            [[ $enabled == ON ]] && extra+=(-DAU3_USE_WHATTHEFFT=1 "${wtfft[@]}")
            "$cxx" -std=c++17 -O3 -DNDEBUG -DFFT_API= -DUTILITY_API= \
                "${wxflags[@]}" -I"$au" "$here/audacity/probe.cpp" "$au/au3-fft/RealFFTf.cpp" \
                "${wxlibs[@]}" -pthread "${extra[@]}" -o "$b/probe"
            ;;
        blender)
            includes=()
            for d in "$src"/{intern,source/blender}/*/; do includes+=("-I$d"); done
            if [[ $enabled == ON ]]; then
                extra+=(-DWITH_OCEAN_WHATTHEFFT "${wtfft[@]}")
            else
                extra+=(-lfftw3)
            fi
            "$cxx" -std=c++20 -funsigned-char -DNDEBUG -DWITH_OCEANSIM -O3 \
                -ffunction-sections -fdata-sections "${includes[@]}" \
                -I"$src/intern/guardedalloc/intern" -I"$src/source/blender/blenkernel/intern" \
                -I"$src/source/blender/blenlib/intern" "$here/blender/probe.cpp" \
                -Wl,--gc-sections "${extra[@]}" -o "$b/probe"
            ;;
        flint)
            flint=${FLINT_PREFIX:?Set FLINT_PREFIX to the installed FLINT prefix}
            "$cc" -std=c11 -O3 -march=native -ffp-contract=off -I"$flint/include" \
                "$here/flint/probe.c" -L"$flint/lib" -Wl,-rpath,"$flint/lib" \
                -lflint "${wtfft[@]}" -lm -o "$out/probe"
            break
            ;;
        *) echo "Unknown native host $host" >&2; exit 2 ;;
    esac
done
