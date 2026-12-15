#!/usr/bin/env bash
# Run from any directory. Explicit test stage is the only command that reads rt/test.parquet.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"
OUT="${OUT:-runs/optimization}"
BASE6="${BASE6:-$OUT/a800-main}"
EXTRA6="${EXTRA6:-$OUT/rt6-s101-102}"
ALL12="${ALL12:-$OUT/rt12-s100-102}"
ANALYSIS="${ANALYSIS:-$OUT/analysis}"
runs=("$BASE6" "$EXTRA6" "$ALL12")
plot=()
if [[ "${PLOT:-0}" == 1 ]]; then plot=(--plot); fi
export PYTHONUNBUFFERED=1

case "${1:-help}" in
  plan)
    "$PY" optimization/run.py plan --layers 6 --seeds 101 102
    "$PY" optimization/run.py plan --layers 12 --seeds 100 101 102 ;;
  check)
    "$PY" optimization/run.py check --layers 12 --seeds 100 101 102
    "$PY" optimization/test_optimization.py -v ;;
  smoke)
    "$PY" optimization/run.py smoke --layers 12 --seeds 101 --out "$OUT/smoke-rt12-s101" ;;
  rt6-base)
    "$PY" optimization/run.py train --suite main --layers 6 --seeds 100 \
      --jobs-per-gpu "${JOBS:-1}" --out "$BASE6" ;;
  rt6)
    "$PY" optimization/run.py train --suite main --layers 6 --seeds 101 102 \
      --jobs-per-gpu "${JOBS:-1}" --out "$EXTRA6" ;;
  rt12)
    "$PY" optimization/run.py train --suite main --layers 12 --seeds 100 101 102 \
      --jobs-per-gpu "${JOBS:-1}" --out "$ALL12" ;;
  validation|summary)
    split=validation
    if [[ "$1" == "summary" ]]; then split=test; fi
    "$PY" optimization/analyze.py "${runs[@]}" --split "$split" --expect-seeds 100 101 102 \
      --out "$ANALYSIS" --reference reports/复现结果总表.csv "${plot[@]}" ;;
  overfit)
    "$PY" optimization/overfit.py "${runs[@]}" --expect-seeds 100 101 102 \
      --out "$ANALYSIS" "${plot[@]}" ;;
  test)
    # Verify the entire comparison before using the held-out split.
    "$PY" optimization/analyze.py "${runs[@]}" --expect-seeds 100 101 102 --out "$ANALYSIS" \
      --reference reports/复现结果总表.csv
    for dir in "${runs[@]}"; do
      "$PY" optimization/run.py test --out "$dir" --jobs-per-gpu "${JOBS:-1}"
    done ;;
  *)
    echo "bash optimization/a800.sh {plan|check|smoke|rt6-base|rt6|rt12|validation|overfit|test|summary}"
    exit 2 ;;
esac
