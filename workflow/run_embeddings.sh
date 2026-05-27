#!/usr/bin/env bash
# Run from project root: bash workflow/run_embeddings.sh

# to run chmod +x /path-to-code/ML-AMP-PIPELINE/workflow/run_embeddings.sh
set -euo pipefail

# ── Python environment (uv) ───────────────────────────────────────────────────
VENV="$(dirname "$0")/../.venv"
if [ ! -d "$VENV" ]; then
    echo "ERROR: .venv not found. Run 'uv sync' from the project root first."
    exit 1
fi
source "$VENV/bin/activate"

mkdir -p results/features/lstm results/features/gpt results/features/finetuned

echo "=== [1/4] DRAMP training data ==="
python src/embeddings/esm_qsar_features.py \
  --input_csv  "data/databases/dramp/processed/dramp_coli.csv" \
  --output_h5  "data/databases/dramp/processed/dramp_coli.h5"

echo "=== [2/4] LSTM-generated sequences ==="
python src/embeddings/esm_qsar_features.py \
  --input_csv  "results/filtering/lstm_filtered_sequences.csv" \
  --output_h5  "results/features/lstm/lstm_filtered.h5"

echo "=== [3/4] GPT-generated sequences ==="
python src/embeddings/esm_qsar_features.py \
  --input_csv  "results/filtering/gpt_filtered_sequences.csv" \
  --output_h5  "results/features/gpt/gpt_filtered.h5"

echo "=== [4/4] Finetuned-generated sequences ==="
python src/embeddings/esm_qsar_features.py \
  --input_csv  "results/filtering/finetuned_filtered_sequences.csv" \
  --output_h5  "results/features/finetuned/finetuned_filtered.h5"

echo "=== All embeddings done ==="
