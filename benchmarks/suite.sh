#!/usr/bin/env bash
# Run sequentially to avoid contention between measurements. Supply the seed
# explicitly to replay a published run. Default to the committed snapshot.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=${BENCH_DIR:-benchmarks/runs/suite}
seed=${SEED:-$((16#$(git rev-parse --short=8 HEAD)))}
mkdir -p "$dest"
if [[ -e "$dest/holdout.csv" || -e "$dest/standard" || -e "$dest/validation" ]]; then
    echo "Choose a fresh BENCH_DIR for this comparison" >&2
    exit 2
fi
if [[ -n ${REPLAY:-} ]]; then
    # A previously measured manifest is useful as a regression test.
    cp "$REPLAY" "$dest/holdout.csv"
else
    python benchmarks/holdout.py --seed "$seed" "$@" > "$dest/holdout.csv"
fi
mapfile -t lengths < <(awk -F, 'NR>1 {print $1}' "$dest/holdout.csv")
mapfile -t small < <(awk -F, 'NR>1 && $1<16384 {print $1}' "$dest/holdout.csv")
[[ ${#lengths[@]} = 60 && ${#small[@]} = 36 ]]
BENCH_DIR="$dest/standard" BATCH=1 bash benchmarks/run.sh
BENCH_DIR="$dest/validation" BATCH=1 bash benchmarks/run.sh "${lengths[@]}"
BENCH_DIR="$dest/validation" BATCH=8 bash benchmarks/run.sh "${small[@]}"
