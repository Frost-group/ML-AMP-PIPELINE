# ML-AMP-PIPELINE

Pipeline for generating and evaluating novel antimicrobial peptides (AMPs) using generative language models and a multi-seed MIC predictor.

---

## Pipeline overview

```
[1] Train generative models          src/generation/gpt_new.jl
                                     src/generation/finetune_gpt.jl
        ↓
[2] Generate peptides                src/generation/run_generation.jl
        ↓
[3] Physicochemical filtering        src/filtering/sorting.py
        ↓
[4] ESM-2 + QSAR embeddings          src/embeddings/esm_qsar_features.py
        ↓
[5] Multi-seed MIC prediction        workflow/multiple_seed.py
        ↓
[6] Select top-100 candidates        src/selection/selecting_amps.py
```

Steps 2–6 are orchestrated by `workflow/run_pipeline.sh`.  
Step 1 (training) is a one-time prerequisite and is run separately.

---

## Repository structure

```
data/
  databases/
    dbaasp/processed/DBAASP<30.txt      training data for GPT/LSTM
    ampsphere/ampsphere.dat             pre-training data for finetuned model
    dramp/processed/dramp_coli.csv      MIC training data (E. coli)
models/
  generation/
    gpt/gpt_ckpt.jld2
    lstm/lstm_ckpt.jld2
    finetuned/finetuned_model_lowlr3.jld2
results/
  generated/      raw generated sequences
  filtering/      filtered sequences + descriptor CSVs
  features/       ESM+QSAR embeddings (.h5)
  mic_predictions/
  selection/      final top-100 CSVs per model
src/
  generation/     Julia training & generation code
  filtering/      physicochemical filtering
  embeddings/     ESM-2 + QSAR feature extraction
  mic_prediction/ MIC model training and prediction
  selection/      top-candidate ranking
workflow/
  run_pipeline.sh       full pipeline (steps 2–6)
  run_embeddings.sh     step 4 only
  multiple_seed.py      step 5 only
```

---

## Requirements

**Julia** (tested with 1.10+) with packages declared in `Project.toml`.  
Activate the environment before any Julia command:

```bash
julia --project=.   # interactive, or prepend to every command below
```

**Python** dependencies:

```bash
pip install -r requirements.txt
```

---

## Step 1 — Training the generative models

Checkpoints must exist in `models/generation/` before the pipeline can generate sequences.  
If checkpoints are already present, skip to [Step 2](#step-2--running-the-full-pipeline).

### GPT and LSTM — `src/generation/gpt_new.jl`

Hyperparameters are set in the `Args` struct (around line 100 of `gpt_new.jl`). Edit the defaults there before training; they are not exposed as CLI flags.

| Hyperparameter | GPT | LSTM |
|---|---|---|
| `n_embed` | 64 | 64 |
| `n_hidden` | 256 | 256 |
| `n_heads` | 4 | 4 |
| `qk_dim` / `v_dim` | 16 / 16 | 16 / 16 |
| `n_layers` | **4** | **2** |
| `seqlen` | 32 | 32 |
| `batchsz` | 256 | 256 |
| `dropout` | 0.1 | 0.1 |
| `lr` | 1×10⁻³ | 1×10⁻³ |
| train/test split | 90:10 | 90:10 |
| early stopping patience | 5 | 5 |

Training is run from the Julia REPL. The module must be included first, then call `Innisvouls.train()`, which accepts any `Args` field as a keyword to override the defaults:

```julia
# From project root
julia --project=.

# Train GPT  (n_layers=4 is already the default — confirm before running)
julia> include("src/generation/gpt_new.jl")
julia> Innisvouls.train(Innisvouls.GPT;
           ckpt_name = "models/generation/gpt/gpt_ckpt.jld2",
           epochs    = 300)

# Train LSTM  (override n_layers to 2)
julia> Innisvouls.train(Innisvouls.LSTMModel;
           n_layers  = 2,
           ckpt_name = "models/generation/lstm/lstm_ckpt.jld2",
           epochs    = 300)
```

> The checkpoint is saved at the epoch with the best test loss. Early stopping will halt training before `epochs` if the test loss does not improve for 5 consecutive epochs.

---

### Finetuned model — `src/generation/finetune_gpt.jl`

Two-stage training: pre-train on AMPSphere, then fine-tune on DBAASP.

#### Stage 1 — Pre-training on AMPSphere

| Hyperparameter | Value |
|---|---|
| `n_embed` | 128 |
| `n_hidden` | 512 |
| `n_heads` | 4 |
| `qk_dim` / `v_dim` | 16 / 16 |
| `n_layers` | 4 |
| `seqlen` | 128 |
| `batchsz` | 256 |
| `dropout` | 0.1 |
| `lr` | 1×10⁻³ |
| early stopping patience | 15 |

#### Stage 2 — Fine-tuning on DBAASP

Architecture is inherited from Stage 1. Only the optimisation settings change:

| Hyperparameter | Value |
|---|---|
| `lr` | 1×10⁻⁴ |
| `dropout` | 0.1 |
| `batchsz` | 32 |
| early stopping patience | 15 |

#### Running both stages

`finetune_gpt.jl` has a full CLI. Run both stages sequentially with `--both`:

```bash
julia --project=. src/generation/finetune_gpt.jl \
    --both \
    --ampsphere    "data/databases/ampsphere/ampsphere.dat" \
    --dbaasp       "data/databases/dbaasp/processed/DBAASP<30.txt" \
    --pretrain_ckpt "models/generation/finetuned/ampsphere_pretrain.jld2" \
    --finetune_ckpt "models/generation/finetuned/finetuned_model_lowlr3.jld2" \
    --stage2_batchsz 32
```

Or run stages individually:

```bash
# Stage 1 only
julia --project=. src/generation/finetune_gpt.jl \
    --stage1 \
    --ampsphere "data/databases/ampsphere/ampsphere.dat" \
    --pretrain_ckpt "models/generation/finetuned/ampsphere_pretrain.jld2"

# Stage 2 only (requires a Stage 1 checkpoint)
julia --project=. src/generation/finetune_gpt.jl \
    --stage2 \
    --dbaasp       "data/databases/dbaasp/processed/DBAASP<30.txt" \
    --pretrain_ckpt "models/generation/finetuned/ampsphere_pretrain.jld2" \
    --finetune_ckpt "models/generation/finetuned/finetuned_model_lowlr3.jld2" \
    --stage2_batchsz 32
```

---

## Step 2 — Running the full pipeline

### One-time prerequisite: DRAMP training embeddings

The MIC predictor trains on DRAMP data. Generate its embeddings once before running the pipeline:

```bash
python src/embeddings/esm_qsar_features.py \
    --input_csv "data/databases/dramp/processed/dramp_coli.csv" \
    --output_h5 "data/databases/dramp/processed/dramp_coli.h5"
```

### Run the pipeline

```bash
bash workflow/run_pipeline.sh
```

This executes steps 2–6 in order. Skip flags let you resume from any point:

```bash
# Re-run from MIC prediction onwards (embeddings already done)
bash workflow/run_pipeline.sh --skip_generate --skip_filter --skip_embed

# Re-run only the ensemble aggregation and selection
bash workflow/run_pipeline.sh --skip_generate --skip_filter --skip_embed --skip_train --skip_predict
```

| Flag | Skips |
|---|---|
| `--skip_generate` | Julia peptide generation |
| `--skip_filter` | Physicochemical filtering |
| `--skip_embed` | ESM+QSAR embedding computation |
| `--skip_train` | MIC model training |
| `--skip_predict` | Per-seed MIC prediction |
| `--skip_ensemble` | Cross-seed ensemble aggregation |
| `--skip_select` | Top-100 candidate selection |

### Outputs

| File | Description |
|---|---|
| `results/generated/{model}/` | Raw generated sequences |
| `results/filtering/` | Filtered sequences and descriptor CSVs |
| `results/features/{model}/` | ESM+QSAR embeddings (.h5) |
| `results/mic_predictions/combined/ensemble/` | Per-generator ensemble MIC predictions |
| `results/selection/top100_{gpt,lstm,finetuned}.csv` | Final ranked candidates |
