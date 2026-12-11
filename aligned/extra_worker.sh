#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="$1" HF_HOME="$PWD/cache" TOKENIZERS_PARALLELISM=false
offset=$2
queue=()
for samples in 4096 1024 256; do
  for dataset in imdb rt; do
    for method in ar ar-pseudo enc; do
      for layers in 12 6; do
        queue+=("$dataset $layers $method $samples")
      done
    done
  done
done
for ((i=0; i<${#queue[@]}; i++)); do
  read -r dataset layers method samples <<< "${queue[(i+offset)%${#queue[@]}]}"
  output="aligned/results/$dataset"
  if [[ -d "$output/$method-$layers-$samples" ]]; then continue; fi
  printf 'Checking %s %s %s %s\n' "$dataset" "$layers" "$method" "$samples"
  if .venv/bin/python -u aligned/train.py --dataset "$dataset" --layers "$layers" --method "$method" --samples "$samples" --output "$output" --skip-busy; then
    continue
  else
    code=$?
    if ((code != 75)); then exit "$code"; fi
  fi
done
