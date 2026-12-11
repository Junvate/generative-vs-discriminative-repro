#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
gpu=$1
layers=$2
export CUDA_VISIBLE_DEVICES="$gpu" HF_HOME="$PWD/cache" TOKENIZERS_PARALLELISM=false
for samples in 256 1024 4096; do
  for method in enc ar ar-pseudo; do
    result="results/$method-$layers-$samples/result.json"
    if [[ -s $result ]]; then continue; fi
    .venv/bin/python -u reproduce.py --method "$method" --layers "$layers" --samples "$samples"
  done
done
