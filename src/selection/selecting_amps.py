# Ranks antimicrobial peptide (AMP) candidates from ensemble MIC predictions using a
# conservative score (predicted log MIC + weighted uncertainty). Supports per-group
# top-N selection and cross-group combined ranking.

import os

import pandas as pd
import numpy as np
from itertools import combinations
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform


def top_candidates(
    file,
    activity_col="log_mic_ensemble_mean",
    std_col="log_mic_ensemble_std",
    top_n=100,
    std_weight=0.5,
    group="GPT",
    outpath=None
):

    df = pd.read_csv(file)

    cols = [
        "Sequence",
        activity_col,
        std_col,
    ]

    top = (
        df[cols]
        .sort_values(activity_col, ascending=True)
        .head(top_n)
        .copy()
    )

    # Lower is better: low predicted log MIC + low uncertainty
    top["conservative_score"] = top[activity_col] + std_weight * top[std_col]
    top["Group"] = group

    ranked = top.sort_values("conservative_score", ascending=True).reset_index(drop=True)
    if outpath is not None:
        ranked.to_csv(outpath, index=False)
        print(f"Saved top {top_n} ranked peptides to --> {outpath}")
    return ranked


def top_k_combined(
    predictions,
    activity_col="log_mic_ensemble_mean",
    std_col="log_mic_ensemble_std",
    top_k=50_000,
    std_weight=0.5,
    outpath=None,
):
    frames = []
    for group, file in predictions.items():
        df = pd.read_csv(file, usecols=["Sequence", activity_col, std_col])
        df["Group"] = group
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    combined["conservative_score"] = (
        combined[activity_col] + std_weight * combined[std_col]
    )

    ranked = (
        combined
        .sort_values("conservative_score", ascending=True)
        .head(top_k)
        .reset_index(drop=True)
    )
    ranked.insert(0, "rank", ranked.index + 1)

    # column order: rank, Sequence, Group, activity, std, score
    ranked = ranked[["rank", "Sequence", "Group", activity_col, std_col, "conservative_score"]]

    if outpath is not None:
        ranked.to_csv(outpath, index=False)
        print(f"Saved top {top_k} combined ranked peptides to --> {outpath}")
    return ranked


if __name__ == "__main__":

    predictions = {
        "GPT":       "results/mic_predictions/combined/ensemble/gpt_ensemble.csv",
        "LSTM":      "results/mic_predictions/combined/ensemble/lstm_ensemble.csv",
        "Finetuned": "results/mic_predictions/combined/ensemble/finetuned_ensemble.csv",
    }

    os.makedirs("results/selection", exist_ok=True)

    for gen, file in predictions.items():
        ranked = top_candidates(
            file,
            activity_col="log_mic_ensemble_mean",
            std_col="log_mic_ensemble_std",
            top_n=100,
            std_weight=0.5,
            group=gen,
            outpath="results/selection/top100_{}.csv".format(gen.lower()),
        )

    top_k_combined(
        predictions,
        activity_col="log_mic_ensemble_mean",
        std_col="log_mic_ensemble_std",
        top_k=150_000,
        std_weight=0.5,
        outpath="results/selection/top150k.csv",
    )