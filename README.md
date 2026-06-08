# ML-AMP-PIPELINE

A pipeline for generating antimicrobial peptides (AMPs) with character-level
language models (LSTM and GPT) and transfer learning from the AMPSphere genomic
dataset (https://doi-org.iclibezp1.cc.ic.ac.uk/10.1016/j.cell.2024.05.013), and
a committee of minimum inhibitory concentration (MIC) predictors chiefly based
on MLPs on top of ESM-2 protein model pooled features, QSAR features and
a bi-drection LSTM.

This repository is a submission to the [AMP Challenge
2027](https://github.com/szczurek-lab/amp-challenge-2027?tab=readme-ov-file#readme)
in the **Gram-Negative Activity** category.

---

## Authorship and Repository

Canonical repository: https://github.com/lucrezia-z-p/ML-AMP-PIPELINE.git

Full repository designed and implemented by **Lucrezia Polloni**, including the
majority of the codebase. (June 2026)  

Academic supervisor: **Jarvist Moore Frost**

The generative models were originally written in Julia by Jarvist Moore Frost
(see https://github.com/Frost-group/Innisvouls.jl/), based on Dan Stahlke's
Julia Flux implementation of Andrej Karpathy's nanoGPT. 

The MIC predictors are based on prior work by Igor Gonteri and Jarvist Moore
Frost (see
https://github.com/Frost-group/Nornour/tree/main/0006-LSTM-peptides/2025-12-ESM-QSAR
for full development history). 

### Contacts

Lucrezia Polloni
LinkedIn: https://www.linkedin.com/in/lucrezia-polloni/ 
email: zelinda.polloni@gmail.com

Associate Professor Jarvist Moore Frost, Department of Chemistry, Imperial College London.
email: jarvist.frost@imperial.ac.uk


## AMP Challenge 2027 — Quick start

The challenge entry point generates a 50,000-sequence library and a top-100 ranked list targeting gram-negative activity, guided by *E. coli* MIC predictions.

### Prerequisites

- Python 3.11 with [uv](https://docs.astral.sh/uv/) installed
- Julia 1.10+ with the project environment activated (`julia --project=.`)
- Model checkpoints present in `models/` (see [Step 1](#step-1--training-the-generative-models))
- DRAMP training embeddings generated once (see [Step 2](#step-2--running-the-full-pipeline))

### Install dependencies

```bash
uv sync
```

### Run

```bash
uv run generate_gram_neg
```

This runs the full pipeline and writes:

| Output | Contents |
|---|---|
| `generate_gram_neg/library.fasta` | 50,000 unique AMP candidates |
| `generate_gram_neg/top.fasta` | Top-100 ranked sequences |

### Options

```
--n-sequences   Number of sequences in the output library  (default: 50000)
--top-k         Number of top-ranked sequences to output   (default: 100)
--seed          Random seed for reproducible generation    (default: 42)
--length        Maximum generated sequence length          (default: 50)
```

Example with explicit defaults:

```bash
uv run generate_gram_neg --n-sequences 50000 --top-k 100 --seed 42 --length 50
```

### Verify locally

Before pushing, verify the outputs on your machine with `scripts/verify_submission.py`:

```bash
# Verify existing gram_neg/ outputs
uv run python scripts/verify_submission.py

# Generate fresh outputs then verify
uv run python scripts/verify_submission.py --generate

# Also confirm the output is byte-identical across two runs
uv run python scripts/verify_submission.py --generate --reproduce

# Additionally check overlap with a reference antibacterial FASTA
uv run python scripts/verify_submission.py --antibacterial-fasta data/antibacterial.fasta
```

| Flag | Description |
|---|---|
| `--generate` | Run `generate_gram_neg` before checking (regenerates `gram_neg/`) |
| `--reproduce` | Generate a second time and confirm outputs are byte-identical |
| `--antibacterial-fasta PATH` | Check library for overlap and top-list for Levenshtein similarity against a reference FASTA |
| `--similarity-threshold T` | Levenshtein similarity threshold for the top-list check (default: `0.8`) |

### Validate submission (official)

The challenge evaluators run their own copy of the official verifier against the public GitHub URL — nothing extra is needed in this repository. The evaluator command is:

```bash
python verify_submission.py <github-url> generate_gram_neg
```

Running `uv run python scripts/verify_submission.py --generate --reproduce` locally before pushing is sufficient to confirm the submission will pass.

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
[6] Rank top candidates              src/selection/selecting_amps.py
        ↓
[7] Synthesizability ranking         src/selection/amp_synthesizability.py
```

Steps 2–7 are orchestrated by `workflow/run_pipeline.sh`.  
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
  generated/        raw generated sequences
  filtering/        filtered sequences + descriptor CSVs
  features/         ESM+QSAR embeddings (.h5)
  mic_predictions/  per-seed and ensemble MIC predictions
  selection/        intermediate ranked CSVs (see Output files below)
selected/           final synthesis shortlists and FASTA libraries (see Output files below)
src/
  generation/       Julia training & generation code
  filtering/        physicochemical filtering
  embeddings/       ESM-2 + QSAR feature extraction
  mic_prediction/   MIC model training and prediction
  selection/        top-candidate ranking and synthesizability scoring
  amp_challenge_2027/
    generate_gram_neg.py  AMP Challenge 2027 entry point (gram-negative category)
generate_gram_neg/  challenge submission outputs (written by generate_gram_neg)
  library.fasta         50,000-sequence AMP library
  top.fasta             top-100 ranked sequences
scripts/
  verify_submission.py  local verifier (mirrors the official challenge verifier)
workflow/
  run_pipeline.sh       full pipeline (steps 2–7)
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

**Python** dependencies are managed with [uv](https://docs.astral.sh/uv/).  
`pyproject.toml` declares the direct dependencies; `uv.lock` pins every package
(direct + transitive) to exact versions and is committed to the repository.

### Python setup

1. Install uv (once per machine):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

2. Create the virtual environment and install all dependencies from the lockfile:

```bash
uv sync
```

This creates `.venv/` in the project root with a reproducible Python 3.11
environment. Anyone running `uv sync` on any machine gets bit-for-bit the same
packages.

3. Activate the environment before running any Python command manually:

```bash
source .venv/bin/activate
```

Or prefix individual commands with `uv run`:

```bash
uv run python src/embeddings/esm_qsar_features.py --input_csv ...
```

The workflow shell scripts (`workflow/run_pipeline.sh`,
`workflow/run_embeddings.sh`) activate the venv automatically — no manual
activation needed when running the pipeline.

### Adding or updating dependencies

```bash
uv add somepackage          # add a new dependency (updates pyproject.toml + uv.lock)
uv lock --upgrade           # upgrade all packages to latest allowed versions
```

Commit both `pyproject.toml` and `uv.lock` after any dependency change.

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
    --pretrain_ckpt "models/generation/finetuned/ampsphere_pretrain3.jld2" \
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

This executes steps 2–7 in order. Skip flags let you resume from any point:

```bash
# Re-run from MIC prediction onwards (embeddings already done)
bash workflow/run_pipeline.sh --skip_generate --skip_filter --skip_embed

# Re-run only selection and synthesizability (predictions already done)
bash workflow/run_pipeline.sh --skip_generate --skip_filter --skip_embed --skip_train --skip_predict --skip_ensemble
```

| Flag | Skips |
|---|---|
| `--skip_generate` | Julia peptide generation |
| `--skip_filter` | Physicochemical filtering |
| `--skip_embed` | ESM+QSAR embedding computation |
| `--skip_train` | MIC model training |
| `--skip_predict` | Per-seed MIC prediction |
| `--skip_ensemble` | Cross-seed ensemble aggregation |
| `--skip_select` | Top-candidate ranking (step 6) |
| `--skip_synth` | Synthesizability ranking (step 7) |

---

## Step 6 — Candidate ranking (`selecting_amps.py`)

`src/selection/selecting_amps.py` produces two types of output from the ensemble MIC predictions:

**Per-model top-100 CSVs** — the 100 best peptides from each generative model, ranked by conservative score (mean predicted log MIC + 0.5 × std), saved to:

- `results/selection/top100_gpt.csv`
- `results/selection/top100_lstm.csv`
- `results/selection/top100_finetuned.csv`

**Combined large pool** — top 150 000 peptides across all three models combined, ranked by conservative score, saved to `results/selection/top150k.csv`. This is the input for the synthesizability step. 

---

## Step 7 — Synthesizability ranking (`amp_synthesizability.py`)

`src/selection/amp_synthesizability.py` scores every candidate for solid-phase peptide synthesis (SPPS) feasibility. It runs two scoring passes and produces eight output files.

The **top-50k pass** (`run_top50k_pipeline`) is the primary one: it loads `top150k.csv`, scores all peptides, and produces every synthesis shortlist file. A secondary per-model pass runs on the three per-model top-100 CSVs for internal cross-reference only; it does not write shortlist files.

### Synthesizability scoring

Each peptide receives a composite synthesizability score (0–100) computed from six approximately equally weighted dimensions using modlAMP [4] descriptors:

| Dimension | Weight | What it captures |
|---|---|---|
| Instability index | 17% | In-vivo stability (Guruprasad 1990) |
| Length | 16% | SPPS coupling yield by chain length |
| Net charge (pH 7.4) | 17% | Solubility and membrane attraction |
| Hydrophobicity (KD) | 17% | On-resin aggregation risk |
| Motif penalties | 17% | Known SPPS failure patterns (multi-Cys, di-Pro, hydrophobic runs ≥5, etc.) |
| Amphipathicity | 16% | Hydrophobic moment (Eisenberg) |

Each peptide is then classified as **PASS**, **WARN**, or **FAIL** and the flag is included as a `synthesis_flag` column in every output CSV:

| Flag | Meaning |
|---|---|
| PASS | No synthesis threshold breached. Safe to order. |
| WARN | One minor breach (e.g. instability slightly above 40). Achievable with precautions — request LC-MS QC on delivery. |
| FAIL | Multiple breaches or a single critical breach (excess hydrophobicity, length > 30, motif flags). Excluded from all synthesis shortlists. |

### Peptide identifiers (`peptide_id`)

Every peptide is assigned a stable identifier of the form `LP_{model}{N}`, where the prefix encodes the generative model:

| Model | Prefix | Example |
|---|---|---|
| GPT | `G` | `LP_G001` |
| LSTM | `L` | `LP_L042` |
| Fine-tuned | `FT` | `LP_FT007` |

The number `N` reflects the peptide's **synthesizability rank within its model** in the top-50k pool. The same `peptide_id` appears consistently across all output files — a peptide that appears in both `top100_synthesis.csv` and `top50k_synthesis.csv` carries the same identifier in both.

### Output files

The script produces eight files split across two directories.

#### `results/selection/` — complete ranked tables (diagnostic)

| File | Input pool | Contents |
|---|---|---|
| `synthesizability_ranked.csv` | 100 PASS peptides (from top-50k pool) | Same peptides as `top100_synthesis.csv`, re-sorted by synthesizability score descending (rank 1 = most synthesizable); all PASS |
| `synthesizability_summary.txt` | — | Human-readable report derived from `synthesizability_ranked.csv`: per-model breakdown, top-25 by synth score, motif flag frequency |
| `top50k_synthesizability_ranked.csv` | top150k pool | Top 50 000 PASS+WARN peptides ranked by synthesizability; FAIL already removed |
| `top50k_synthesizability_ranked.txt` | — | Corresponding report for the large-pool pipeline |

#### `selected/` — synthesis shortlists (actionable)

These files contain only the peptides recommended for ordering, **sorted by predicted MIC ascending** (most potent = row 1). Both shortlists are derived from the top-50k pipeline:

- **`top100_synthesis.csv` — PASS only.** The 100 lowest-MIC PASS peptides from the top-50k pool. High-confidence candidates for direct ordering.
- **`top50k_synthesis.csv` — PASS + WARN.** All PASS and WARN peptides from the top-50k pool. Broader screening library; request LC-MS QC on delivery for any WARN entry.

The `rank` column is the **synthesizability rank within the 50k pool** — it is not the row position. Use it to cross-reference a peptide's synthesis quality against its MIC-ranked position.

| File | Source | Filter | `rank` column meaning | Row order |
|---|---|---|---|---|
| `top100_synthesis.csv` | top-50k pool (42,155 PASS) | PASS only | Synthesizability rank within the 50k pool | MIC ascending (most potent first) |
| `top50k_synthesis.csv` | top-50k pool | PASS + WARN | Synthesizability rank within the 50k pool | MIC ascending (most potent first) |
| `VINCI_library_top100.fasta` | `top100_synthesis.csv` | PASS only | — | Same as `top100_synthesis.csv` |
| `VINCI_library_50k.fasta` | `top50k_synthesis.csv` | PASS + WARN | — | Same as `top50k_synthesis.csv` |

FASTA headers use the `peptide_id` (e.g. `>LP_G001`), so every sequence can be traced back to its row in the ranked tables.

### Running the synthesizability step standalone

```bash
python src/selection/amp_synthesizability.py
```

Filter stringency is fixed per output: `top100_synthesis.csv` always uses **PASS only**; `top50k_synthesis.csv` always uses **PASS + WARN**.

---

## Databases used for training

**GPT, LSTM and fine-tuning:** DBAASP [1] — filtered to peptides with unmodified termini, canonical amino acids, unique sequences, and length < 30 residues, yielding 6,853 sequences.

**Pre-training (finetuned model):** AMPSphere [2] — filtered to canonical amino acids, unique sequences, and length < 100 residues.

**MIC prediction:** DRAMP [3] — filtered to AMPs active against *E. coli*. All values were converted to µg/mL using the calculated peptide molecular weight; multiple values for the same peptide were reduced to the geometric mean. MIC values were log₁₀-transformed prior to modelling. After removing sequences with non-canonical amino acids, special characters, and duplicates, 1,793 peptides remained.

---

## References

[1] Pirtskhalava M. et al. DBAASP v3: database of antimicrobial/cytotoxic activity and structure of peptides as a resource for development of new therapeutics. *Nucleic Acids Research* 49, D288–D297 (2021). https://doi.org/10.1093/nar/gkaa991

[2] Santos-Júnior C. D. et al. AMPSphere: The Worldwide Survey of Prokaryotic Antimicrobial Peptides (2022). https://doi.org/10.5281/zenodo.6511404

[3] Shi G. et al. DRAMP 3.0: An Enhanced Comprehensive Data Repository of Antimicrobial Peptides. *Nucleic Acids Res.* 50, D488–D496 (2022). https://doi.org/10.1093/nar/gkab651

[4] Müller, A. T.; Gabernet, G.; Hiss, J. A.; Schneider, G. modlAMP: Python for Antimicrobial Peptides. Bioinformatics 2017, 33 (17), 2753–2755. https://doi.org/10.1093/bioinformatics/btx285.

[5] Lin, Zeming, Halil Akin, Roshan Rao, et al. ‘Evolutionary-Scale Prediction of Atomic-Level Protein Structure with a Language Model’. Science 379, no. 6637 (2023): 1123–30. https://doi.org/10.1126/science.ade2574.

[6] Dong-Sheng, C.; Qing-Song, X.; Yi-Zeng, L. Propy: A Tool to Generate Various Modes of Chou’s PseAAC. Bioinformatics 2013, 29 (7), 960–962. https://doi.org/10.1093/bioinformatics/btt072.

