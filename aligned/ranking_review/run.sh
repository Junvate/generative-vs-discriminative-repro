#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
root=aligned/ranking_review
export TOKENIZERS_PARALLELISM=false HF_HOME="$PWD/cache"
worker() {
 local gpu=$1 seed=$2 method=$3 ds=$4 layers=$5 n=$6
 export CUDA_VISIBLE_DEVICES="$gpu"
 .venv/bin/python -u "$root/train.py" --seed "$seed" --dataset "$ds" --method "$method" --layers "$layers" --samples "$n" --output "$root/s$seed/$ds"
}
pids=()
for spec in '0 101 enc imdb 12 256' '1 101 ar imdb 12 256' '2 102 enc imdb 12 256' '3 102 ar imdb 12 256' '4 101 ar rt 6 1024' '5 101 ar-pseudo rt 6 1024' '6 102 ar rt 6 1024' '7 102 ar-pseudo rt 6 1024'; do
 read -r gpu seed method ds layers n <<< "$spec"
 worker "$gpu" "$seed" "$method" "$ds" "$layers" "$n" > "$root/logs/$ds-$method-$seed.log" 2>&1 &
 pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
