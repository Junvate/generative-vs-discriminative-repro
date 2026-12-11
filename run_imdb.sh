#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
run_layer() {
  export CUDA_VISIBLE_DEVICES="$1" HF_HOME="$PWD/cache" TOKENIZERS_PARALLELISM=false
  layers=$2
  for samples in 256 1024 4096; do
    for method in enc ar ar-pseudo; do
      if [[ -s results-imdb/$method-$layers-$samples/result.json ]]; then continue; fi
      .venv/bin/python -u reproduce_imdb.py --method "$method" --layers "$layers" --samples "$samples" --output results-imdb
    done
  done
}
sha256sum -c imdb-assets.sha256
mkdir -p logs-imdb
run_layer "$1" 6 > logs-imdb/6-layer.log 2>&1 &
small=$!
run_layer "$2" 12 > logs-imdb/12-layer.log 2>&1 &
large=$!
status=0
wait "$small" || status=1
wait "$large" || status=1
(( status == 0 ))
.venv/bin/python - <<'PY'
import csv
import json
from pathlib import Path

folder = Path("results-imdb")
rows = [json.loads(path.read_text()) for path in sorted(folder.glob("*/result.json"))]
assert len(rows) == 18
with (folder / "summary.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
PY
