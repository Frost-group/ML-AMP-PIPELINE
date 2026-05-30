#!/usr/bin/env python3

# multiple_seed.py
# ================
# Three-phase pipeline for multi-seed MIC prediction.

# Phase 1 – Training
#     Train 8 model configurations with seeds [42, 77, 123].
#     Checkpoints saved to:
#         models/mic_prediction/<model_tag>/seed_<seed>/model.pt

# Phase 2 – Prediction
#     For each seed, run predict_mic_combined.py (MLP ESM+QSAR + pure BiLSTM)
#     on three generated-peptide feature files (gpt / lstm / finetuned):
#         results/mic_predictions/combined/seed_<seed>/<generator>_preds.csv

# Phase 3 – Ensemble
#     Merge per-seed log_MIC_ensemble values, compute cross-seed mean + std:
#         results/mic_predictions/combined/ensemble/<generator>_ensemble.csv

# Run from the project root:
#     python workflow/multiple_seed.py
#     python workflow/multiple_seed.py --skip_train
#     python workflow/multiple_seed.py --skip_predict

# For this pipeline, the ensemble MIC predictor chosen was: 0.6 MLP (ESM+QSAR) + 0.4 pure BiLSTM.

import argparse
import os
import subprocess
import sys

import h5py
import pandas as pd

# ── Seeds & paths ─────────────────────────────────────────────────────────────

SEEDS    = [42, 77, 123]
TRAIN_H5 = "data/databases/dramp/processed/dramp_coli.h5"

GENERATORS = {
    "gpt":       "results/features/gpt/gpt_filtered.h5",
    "lstm":      "results/features/lstm/lstm_filtered.h5",
    "finetuned": "results/features/finetuned/finetuned_filtered.h5",
}

# ── Model configurations ──────────────────────────────────────────────────────
# Keys map to the model-tag used in checkpoint / result directory names.

MODELS = {
    # Table 1 – MLP
    "mlp_both": dict(                         # MLP (ESM+QSAR)
        model="mlp", feature_type="both",
        hidden_dims=[128, 64],
        dropout=0.5, lr=1e-3, epochs=40,
    ),
    # "mlp_esm": dict(                          # MLP (ESM-only)
    #     model="mlp", feature_type="esm",
    #     hidden_dims=[128, 64],
    #     dropout=0.4, lr=3e-3, epochs=45,
    # ),

    # Table 2 – BiLSTM (full ESM sequence)
    # "bilstm_qsar": dict(                      # BiLSTM (+QSAR)
    #     model="bilstm", feature_type="both",
    #     mlp_hidden=[64, 32], lstm_hidden=128, lstm_layers=1,
    #     dropout=0.3, lr=3e-4, epochs=40,
    # ),
    "bilstm": dict(                           # BiLSTM (pure, ESM-only)
        model="bilstm", pure_bilstm=True,
        mlp_hidden=[64, 32], lstm_hidden=256, lstm_layers=1,
        dropout=0.5, lr=3e-4, epochs=40,
    ),

    
    # Table 2 – BiLSTM_SEQ (learned AA embedding)
    # "bilstm_seq": dict(                  # BiLSTM Seq
    #     model="bilstm_seq", pure_bilstm=True,
    #     mlp_hidden=[64, 32], lstm_hidden=256, lstm_layers=1,
    #     embed_dim=64, dropout=0.5, lr=3e-4, epochs=40,
    # ),

    # Table 2 – BiLSTM_SEQ (learned AA embedding)
    # "bilstm_seq_qsar": dict(                  # BiLSTM Seq (+QSAR)
    #     model="bilstm_seq",
    #     mlp_hidden=[64, 32], lstm_hidden=128, lstm_layers=1,
    #     embed_dim=64, dropout=0.5, lr=3e-4, epochs=40,
    # ),

    # Table 2 – BiLSTM_SEQ_ESM (AA embedding + pooled ESM)
#     "bilstm_seq_esm": dict(                   # BiLSTM Seq (+ESM, no QSAR)
#         model="bilstm_seq_esm", pure_bilstm=True,
#         mlp_hidden=[128, 64], lstm_hidden=64, lstm_layers=1,
#         embed_dim=32, dropout=0.4, lr=1e-3, epochs=40,
#     ),
#     "bilstm_seq_esm_qsar": dict(              # BiLSTM Seq (+ESM+QSAR)
#         model="bilstm_seq_esm",
#         mlp_hidden=[128, 64], lstm_hidden=128, lstm_layers=1,
#         embed_dim=32, dropout=0.4, lr=3e-3, epochs=40,
#     ),
    
    }

# predict_mic_combined.py expects MLP(ESM+QSAR) + pure BiLSTM
COMBINED_MLP_TAG    = "mlp_both"
COMBINED_BILSTM_TAG = "bilstm"

# ── Path helpers ──────────────────────────────────────────────────────────────

def ckpt_path(model_tag: str, seed: int) -> str:
    return os.path.join("models", "mic_prediction", model_tag, f"seed_{seed}", "model.pt")


def pred_csv_path(model_tag: str, seed: int, generator: str) -> str:
    return os.path.join(
        "results", "mic_predictions", model_tag, f"seed_{seed}", f"{generator}_preds.csv"
    )


def ensemble_csv_path(model_tag: str, generator: str) -> str:
    return os.path.join(
        "results", "mic_predictions", model_tag, "ensemble", f"{generator}_ensemble.csv"
    )


def h5_n_samples(h5_path: str) -> int:
    with h5py.File(h5_path, "r") as f:
        return int(f.attrs.get("n_samples", f["sequences"].shape[0]))


def run(cmd: list[str]) -> None:
    print("  CMD:", " ".join(cmd))
    subprocess.run(cmd, check=True)

# ── Phase 1: Training ─────────────────────────────────────────────────────────

def build_train_cmd(model_tag: str, cfg: dict, seed: int) -> list[str]:
    ckpt = ckpt_path(model_tag, seed)
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)

    cmd = [
        sys.executable, "src/mic_prediction/train_mic.py",
        "--h5_file",    TRAIN_H5,
        "--model",      cfg["model"],
        "--dropout",    str(cfg["dropout"]),
        "--lr",         str(cfg["lr"]),
        "--epochs",     str(cfg["epochs"]),
        "--seed",       str(seed),
        "--save_model", ckpt,
        "--no_plot",
    ]

    if cfg.get("feature_type"):
        cmd += ["--feature_type", cfg["feature_type"]]
    if cfg.get("pure_bilstm"):
        cmd += ["--pure_bilstm"]
    if cfg.get("hidden_dims"):
        cmd += ["--hidden_dims"] + [str(x) for x in cfg["hidden_dims"]]
    if cfg.get("mlp_hidden"):
        cmd += ["--mlp_hidden"] + [str(x) for x in cfg["mlp_hidden"]]
    if cfg.get("lstm_hidden"):
        cmd += ["--lstm_hidden", str(cfg["lstm_hidden"])]
    if cfg.get("lstm_layers"):
        cmd += ["--lstm_layers", str(cfg["lstm_layers"])]
    if cfg.get("embed_dim"):
        cmd += ["--embed_dim", str(cfg["embed_dim"])]

    return cmd


def phase_train() -> None:
    print("\n" + "=" * 60)
    print("PHASE 1: TRAINING  ({} models × 3 seeds)".format(len(MODELS)))
    print("=" * 60)

    for model_tag, cfg in MODELS.items():
        for seed in SEEDS:
            ckpt = ckpt_path(model_tag, seed)
            if os.path.exists(ckpt):
                print(f"\n  [skip] {model_tag} seed={seed} — checkpoint exists")
                continue

            print(f"\n  ── {model_tag}  seed={seed} ──")
            run(build_train_cmd(model_tag, cfg, seed))

# ── Phase 2: Prediction ───────────────────────────────────────────────────────

def phase_predict() -> None:
    print("\n" + "=" * 60)
    print("PHASE 2: PREDICTION  (3 seeds × 3 generators)")
    print("=" * 60)

    for seed in SEEDS:
        mlp_ckpt    = ckpt_path(COMBINED_MLP_TAG,    seed)
        bilstm_ckpt = ckpt_path(COMBINED_BILSTM_TAG, seed)

        for gen_tag, h5_file in GENERATORS.items():
            out_csv = pred_csv_path("combined", seed, gen_tag)
            os.makedirs(os.path.dirname(out_csv), exist_ok=True)

            if os.path.exists(out_csv):
                expected = h5_n_samples(h5_file)
                actual   = sum(1 for _ in open(out_csv)) - 1  # subtract header
                if actual == expected:
                    print(f"\n  [skip] combined seed={seed} {gen_tag} — predictions exist ({actual} rows)")
                    continue
                print(f"\n  [stale] combined seed={seed} {gen_tag} — {actual} rows in CSV vs {expected} in H5, re-running")
                os.remove(out_csv)

            print(f"\n  ── combined  seed={seed}  generator={gen_tag} ──")
            run([
                sys.executable, "src/mic_prediction/predict_mic_combined.py",
                "--h5_file",     h5_file,
                "--mlp_ckpt",    mlp_ckpt,
                "--bilstm_ckpt", bilstm_ckpt,
                "--out_csv",     out_csv,
            ])

# ── Phase 3: Ensemble aggregation ────────────────────────────────────────────

def phase_ensemble() -> None:
    print("\n" + "=" * 60)
    print("PHASE 3: ENSEMBLE  (aggregate across 3 seeds per generator)")
    print("=" * 60)

    model_tag = "combined"
    seed_col  = lambda s: f"log_mic_ensemble_seed{s}"

    for gen_tag in GENERATORS:
        per_seed = []
        ok = True
        for seed in SEEDS:
            csv = pred_csv_path(model_tag, seed, gen_tag)
            if not os.path.exists(csv):
                print(f"\n  [warn] {csv} not found — skipping {gen_tag} ensemble")
                ok = False
                break
            df = (
                pd.read_csv(csv)[["Sequence", "log_MIC_ensemble"]]
                .rename(columns={"log_MIC_ensemble": seed_col(seed)})
            )
            per_seed.append(df)

        if not ok:
            continue

        ens = per_seed[0]
        for df in per_seed[1:]:
            ens = ens.merge(df, on="Sequence", how="inner")

        cols = [seed_col(s) for s in SEEDS]
        ens["log_mic_ensemble_mean"] = ens[cols].mean(axis=1)
        ens["log_mic_ensemble_std"]  = ens[cols].std(axis=1)

        # re-order columns for readability
        ens = ens[["Sequence", *cols, "log_mic_ensemble_mean", "log_mic_ensemble_std"]]

        out = ensemble_csv_path(model_tag, gen_tag)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        ens.to_csv(out, index=False)
        print(f"\n  Saved {len(ens)} rows → {out}")
        print(f"    mean log_MIC_ensemble  mean={ens['log_mic_ensemble_mean'].mean():.3f}"
              f"  std={ens['log_mic_ensemble_std'].mean():.3f}")

# ── Entry point ───────────────────────────────────────────────────────────────

def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Multi-seed MIC training + ensemble prediction pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--skip_train",    action="store_true", help="Skip Phase 1 (training)")
    p.add_argument("--skip_predict",  action="store_true", help="Skip Phase 2 (prediction)")
    p.add_argument("--skip_ensemble", action="store_true", help="Skip Phase 3 (ensemble)")
    return p.parse_args()


def main() -> None:
    args = get_args()
    if not args.skip_train:
        phase_train()
    if not args.skip_predict:
        phase_predict()
    if not args.skip_ensemble:
        phase_ensemble()
    print("\nAll done.")


if __name__ == "__main__":
    main()
