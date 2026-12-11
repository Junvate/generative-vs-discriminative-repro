#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="$PWD/cache" TOKENIZERS_PARALLELISM=false
sha256sum -c assets.sha256 -c imdb-assets.sha256
mkdir -p aligned/logs
worker() {
  local dataset=$1 layers=$2 gpu=$3 samples method output
  export CUDA_VISIBLE_DEVICES="$gpu"
  output="aligned/results/$dataset"
  for method in enc ar ar-pseudo; do
    if [[ ! -s aligned/smoke/$dataset/$method-$layers-16/result.json ]]; then
      .venv/bin/python -u aligned/train.py --dataset "$dataset" --layers "$layers" --method "$method" --samples 16 --smoke --output "aligned/smoke/$dataset" || return
    fi
  done
  for samples in 256 1024 4096; do
    for method in enc ar ar-pseudo; do
      if [[ ! -s "$output/$method-$layers-$samples/result.json" ]]; then
        .venv/bin/python -u aligned/train.py --dataset "$dataset" --layers "$layers" --method "$method" --samples "$samples" --output "$output" || return
      fi
    done
  done
}
worker rt 6 0 > aligned/logs/rt-6.log 2>&1 &
p1=$!
worker rt 12 1 > aligned/logs/rt-12.log 2>&1 &
p2=$!
worker imdb 6 2 > aligned/logs/imdb-6.log 2>&1 &
p3=$!
worker imdb 12 3 > aligned/logs/imdb-12.log 2>&1 &
p4=$!
status=0
for pid in "$p1" "$p2" "$p3" "$p4"; do wait "$pid" || status=1; done
(( status == 0 ))
.venv/bin/python - <<'PY'
import csv
import json
from pathlib import Path
folder = Path("aligned/results")
rows = [json.loads(path.read_text()) for path in sorted(folder.glob("*/*/result.json"))]
assert len(rows) == 36
with (folder / "summary.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
PY
