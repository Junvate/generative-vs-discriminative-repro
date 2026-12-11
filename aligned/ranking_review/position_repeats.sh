#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
root=aligned/ranking_review
run() {
  local seed=$1 gpu=$2
  until [[ -s "$root/s$seed/rt/ar-pseudo-6-1024/result.json" && -s "$root/s$seed/rt/ar-6-1024/result.json" ]]; do sleep 15; done
  for split in validation test; do
    CUDA_VISIBLE_DEVICES="$gpu" TOKENIZERS_PARALLELISM=false .venv/bin/python "$root/position_repeats.py" "$seed" "$split"
  done
}
run 101 4 &
pid=$!
run 102 6
wait "$pid"
