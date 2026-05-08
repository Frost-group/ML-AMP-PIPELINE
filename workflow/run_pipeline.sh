#!/usr/bin/env bash
# Full AMP pipeline: generation → filtering → embeddings → MIC prediction → selection.
#
# Run from project root:
#   chmod +x /Users/lucreziapolloni/MLCode/ML-AMP-PIPELINE/workflow/run_pipeline.sh
#   bash workflow/run_pipeline.sh
#
# Skip flags:
#   --skip_generate     Skip step 1  (Julia peptide generation)
#   --skip_filter       Skip step 2  (physicochemical filtering)
#   --skip_embed        Skip step 3  (ESM+QSAR embeddings for generated seqs)
#   --skip_train        Skip step 4a (MIC model training)
#   --skip_predict      Skip step 4b (per-seed MIC prediction)
#   --skip_ensemble     Skip step 4c (cross-seed ensemble aggregation)
#   --skip_select       Skip step 5  (top-100 candidate selection)
#
# Prerequisites:
#   DRAMP training embeddings must exist before running step 4.
#   If missing, generate them once with:
#     python src/embeddings/esm_qsar_features.py \
#       --input_csv data/databases/dramp/processed/dramp_coli.csv \
#       --output_h5 data/databases/dramp/processed/dramp_coli.h5

set -euo pipefail

# ── Parse flags ───────────────────────────────────────────────────────────────
SKIP_GENERATE=0; SKIP_FILTER=0; SKIP_EMBED=0
SKIP_TRAIN=0;    SKIP_PREDICT=0; SKIP_ENSEMBLE=0; SKIP_SELECT=0

for arg in "$@"; do
    case $arg in
        --skip_generate)  SKIP_GENERATE=1  ;;
        --skip_filter)    SKIP_FILTER=1    ;;
        --skip_embed)     SKIP_EMBED=1     ;;
        --skip_train)     SKIP_TRAIN=1     ;;
        --skip_predict)   SKIP_PREDICT=1   ;;
        --skip_ensemble)  SKIP_ENSEMBLE=1  ;;
        --skip_select)    SKIP_SELECT=1    ;;
        *) echo "Unknown option: $arg"; exit 1 ;;
    esac
done

# ── Prerequisite check ────────────────────────────────────────────────────────
DRAMP_H5="data/databases/dramp/processed/dramp_coli.h5"
if [ ! -f "$DRAMP_H5" ]; then
    echo "ERROR: DRAMP training embeddings not found at $DRAMP_H5"
    echo "Run once before this pipeline:"
    echo "  python src/embeddings/esm_qsar_features.py \\"
    echo "    --input_csv data/databases/dramp/processed/dramp_coli.csv \\"
    echo "    --output_h5 $DRAMP_H5"
    exit 1
fi

# ── Step 1: Generate peptides (Julia) ─────────────────────────────────────────
if [ "$SKIP_GENERATE" -eq 0 ]; then
    echo ""
    echo "=== [1/5] Generating peptides ==="
    julia --project=. src/generation/run_generation.jl \
        --gpt_ckpt      "models/generation/gpt/gpt_ckpt.jld2" \
        --lstm_ckpt     "models/generation/lstm/lstm_ckpt.jld2" \
        --finetune_ckpt "models/generation/finetuned/finetuned_model_lowlr3.jld2"
else
    echo "=== [1/5] Generation skipped ==="
fi

# ── Step 2: Filter sequences ──────────────────────────────────────────────────
if [ "$SKIP_FILTER" -eq 0 ]; then
    echo ""
    echo "=== [2/5] Filtering sequences ==="
    python src/filtering/sorting.py
else
    echo "=== [2/5] Filtering skipped ==="
fi

# ── Step 3: Compute ESM+QSAR embeddings for generated sequences ───────────────
if [ "$SKIP_EMBED" -eq 0 ]; then
    echo ""
    echo "=== [3/5] Computing embeddings ==="
    bash workflow/run_embeddings.sh
else
    echo "=== [3/5] Embeddings skipped ==="
fi

# ── Step 4: Multi-seed training + ensemble MIC prediction ────────────────────
echo ""
echo "=== [4/5] Multi-seed MIC prediction ==="
MULTISEED_FLAGS=()
[ "$SKIP_TRAIN" -eq 1 ]    && MULTISEED_FLAGS+=(--skip_train)
[ "$SKIP_PREDICT" -eq 1 ]  && MULTISEED_FLAGS+=(--skip_predict)
[ "$SKIP_ENSEMBLE" -eq 1 ] && MULTISEED_FLAGS+=(--skip_ensemble)
python workflow/multiple_seed.py "${MULTISEED_FLAGS[@]+"${MULTISEED_FLAGS[@]}"}"

# ── Step 5: Select top-100 candidates per generative model ────────────────────
if [ "$SKIP_SELECT" -eq 0 ]; then
    echo ""
    echo "=== [5/5] Selecting top-100 candidates ==="
    python src/selection/selecting_amps.py
else
    echo "=== [5/5] Selection skipped ==="
fi

echo ""
echo "=== Pipeline complete ==="
echo "Top candidates saved to: results/selection/"
