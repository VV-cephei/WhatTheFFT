#!/usr/bin/env bash
# Run sequentially to avoid contention between measurements. Supply the seed
# explicitly to replay a published run. Default to the committed snapshot.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=${BENCH_DIR:-benchmarks/runs/suite}
seed=${SEED:-$((16#$(git rev-parse --short=8 HEAD)))}
mkdir -p "$dest"
python benchmarks/holdout.py --seed "$seed" > "$dest/holdout.csv"
mapfile -t lengths < <(awk -F, 'NR>1 {print $1}' "$dest/holdout.csv")
mapfile -t small < <(awk -F, 'NR>1 && $1<16384 {print $1}' "$dest/holdout.csv")
[[ ${#lengths[@]} = 60 && ${#small[@]} = 36 ]]
BENCH_DIR="$dest/standard" BATCH=1 bash benchmarks/run.sh
BENCH_DIR="$dest/validation" BATCH=1 bash benchmarks/run.sh "${lengths[@]}"
BENCH_DIR="$dest/validation" BATCH=8 bash benchmarks/run.sh "${small[@]}"
