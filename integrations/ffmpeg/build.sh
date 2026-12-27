#!/usr/bin/env bash
# Build two small FFmpeg executables from a checkout with opt-in.patch applied.
set -euo pipefail
src=$(realpath "${1:?path to FFmpeg checkout}")
dest=$(realpath -m "${2:?directory for out-of-tree builds}")
for variant in stock opt; do
    mkdir -p "$dest/$variant"
    cd "$dest/$variant"
    extra=()
    if [[ "$variant" == opt ]]; then extra+=(--enable-libwhatthefft); fi
    "$src/configure" --disable-autodetect --disable-debug --disable-doc \
        --disable-everything --disable-ffprobe --disable-ffplay \
        --enable-ffmpeg --enable-protocol=file,pipe --enable-filter=afftdn,aresample,aformat,anull,afir \
        --enable-demuxer=pcm_f32le --enable-muxer=pcm_f32le,null \
        --enable-decoder=pcm_f32le --enable-encoder=pcm_f32le,pcm_s16le "${extra[@]}"
    make -j"${JOBS:-4}" ffmpeg
done
