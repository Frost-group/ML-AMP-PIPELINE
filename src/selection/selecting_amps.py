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

if __name__ == "__main__":

    predictions = {
        "GPT":       "results/mic_predictions/combined/ensemble/gpt_ensemble.csv",
        "LSTM":      "results/mic_predictions/combined/ensemble/lstm_ensemble.csv",
        "Finetuned": "results/mic_predictions/combined/ensemble/finetuned_ensemble.csv",
    }

    import os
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