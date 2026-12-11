#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
export HF_HOME="$PWD/cache" TOKENIZERS_PARALLELISM=false
for method in enc ar ar-pseudo; do
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u reproduce.py --method "$method" --layers 6 --samples 16     --epochs 1 --smoke --output smoke
done
bash run.sh 0 6 > logs/6-layer.log 2>&1 &
small=$!
bash run.sh 1 12 > logs/12-layer.log 2>&1 &
large=$!
status=0
wait "$small" || status=1
wait "$large" || status=1
(( status == 0 ))
.venv/bin/python - <<'PY'
import csv
import json
from pathlib import Path
rows = [json.loads(path.read_text()) for path in sorted(Path("results").glob("*/result.json"))]
assert len(rows) == 18
with Path("results/summary.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
PY
