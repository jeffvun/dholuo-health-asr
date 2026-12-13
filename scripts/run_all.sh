#!/usr/bin/env bash
# Full pipeline: data -> fine-tune -> evaluate (3 systems) -> report.
# Run from the repo root on a GPU machine (e.g. Colab T4):  bash scripts/run_all.sh
set -euo pipefail

python -m src.fetch_fleurs
python -m src.data_prep
python -m src.train_whisper_lora --merge
python -m src.evaluate --system mms_zero
python -m src.evaluate --system whisper_zero
python -m src.evaluate --system finetuned --adapter models/whisper-small-dholuo-lora/adapter
python -m src.report --main finetuned
echo "Done. See results/summary.md and results/figures/"
