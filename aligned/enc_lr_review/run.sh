#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export HF_HOME="$PWD/cache" TOKENIZERS_PARALLELISM=false
root=aligned/enc_lr_review
folder=$root/lr1e-5
worker() {
    local dataset=$1 size=$2
    export CUDA_VISIBLE_DEVICES="$3"
    .venv/bin/python -u "$root/train.py" --dataset "$dataset" --method enc --layers 12 --samples "$size" --output "$folder/$dataset"
    while [[ ! -s "$folder/$dataset/enc-12-1024/result.json" ]]; do sleep 10; done
    .venv/bin/python -u "$root/evaluate.py" "$dataset" "$size" "$folder"
}
pids=()
for spec in "rt 1024 0" "imdb 1024 1" "rt 256 3" "rt 4096 4" "imdb 256 5" "imdb 4096 7"; do
    read -r ds n gpu <<< "$spec"
    worker "$ds" "$n" "$gpu" > "$root/logs/$ds-$n.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
