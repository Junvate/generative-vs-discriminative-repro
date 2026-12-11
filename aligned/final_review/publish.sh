#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/aligned/final_review/plot_lib"
prior=-1
while true; do
    count=$(find aligned/final_review/records -name '*.json' | wc -l)
    if (( count > 0 && count != prior )); then
        .venv/bin/python aligned/final_review/report.py
        prior=$count
    fi
    if (( count == 36 )); then break; fi
    sleep 30
done
