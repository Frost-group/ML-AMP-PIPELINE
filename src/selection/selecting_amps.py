import pandas as pd
import numpy as np
from itertools import combinations
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

def score_top20(
    df, df2,
    activity_col="log_MIC_ensemble_mean",
    lev_col="lev_min_weighted",
    dbaasp_col="weighted_lev_to_dbaasp",
    nearest_dbaasp = "nearest_to_dbaasp", 
    top_n=100,
    w_activity=0.75,
    w_lev=0.25,
    w_dbaasp=0.25,
    group = 'GPT',
   
):
    merged = df.merge(df2[["Sequence", "log_MIC_ensemble_mean", "log_MIC_ensemble_std"]],
                      on="Sequence",
                      how="inner")
    if nearest_dbaasp != "nearest_to_dbaasp":
        merged.rename(columns = {nearest_dbaasp: "nearest_to_dbaasp"}, inplace=True)
    cols = ["Sequence", lev_col, "nearest_weighted", activity_col, "log_MIC_ensemble_std", dbaasp_col, "nearest_to_dbaasp"]


    top = (
        merged[cols]
        .sort_values(activity_col, ascending=True)
        .head(top_n)
        .copy()
    )

    print(f"\n{group}")
    print(top[:5])

    # normalize
    a_min, a_max = top[activity_col].min(), top[activity_col].max()
    l_min, l_max = top[lev_col].min(), top[lev_col].max()
    p_min, p_max = top[dbaasp_col].min(), top[dbaasp_col].max()

    top["activity_score"] = 1 - (top[activity_col] - a_min) / (a_max - a_min) if a_max > a_min else 1.0
    top["lev_score"] = 1 - (top[lev_col] - l_min) / (l_max - l_min) if l_max > l_min else 1.0
    top["dbaasp_score"] = (top[dbaasp_col] - p_min) / (p_max - p_min) if p_max > p_min else 1.0

    top["selection_score"] = (
        w_activity * top["activity_score"] +
        w_lev * top["lev_score"] +
        w_dbaasp * top["dbaasp_score"]
    )
    top["Group"] = group 
    sorted = top.sort_values("selection_score", ascending=False).reset_index(drop=True)
    return sorted 

def score_top5(
    df, df2,
    activity_col="log_MIC_ensemble_mean",
    std_col="log_MIC_ensemble_std",
    nearest_dbaasp="nearest_to_dbaasp",
    top_n=100,
    std_weight=1.0,
    group="GPT",
):
    merged = df.merge(
        df2[["Sequence", activity_col, std_col]],
        on="Sequence",
        how="inner"
    )

    if nearest_dbaasp != "nearest_to_dbaasp":
        merged = merged.rename(columns={nearest_dbaasp: "nearest_to_dbaasp"})

    cols = [
        "Sequence",
        "lev_min_weighted",
        "nearest_weighted",
        activity_col,
        std_col,
        "weighted_lev_to_dbaasp",
        "nearest_to_dbaasp",
    ]

    top = (
        merged[cols]
        .sort_values(activity_col, ascending=True)
        .head(top_n)
        .copy()
    )

    # Lower is better: low predicted log MIC + low uncertainty
    top["conservative_score"] = top[activity_col] + std_weight * top[std_col]
    top["Group"] = group

    ranked = top.sort_values("conservative_score", ascending=True).reset_index(drop=True)
    return ranked

if __name__ == "__main__":
    s = pd.read_csv("generated1/finetuned_lowlr3_levenshtein.csv")
    s2 = pd.read_csv("data/data_mean_std_finetuned.csv")

    gpt = pd.read_csv("generated1/gpt_levenshtein_combined.csv")
    gpt2 = pd.read_csv("data/data_mean_std_gpt.csv")

    lstm = pd.read_csv("generated1/lstm_levenshtein_combined.csv")
    lstm2 = pd.read_csv("data/data_mean_std_lstm.csv")

    # selected = score_top20(
    #     s, s2, 
    #     top_n=100,
    #     w_activity=0.8,
    #     w_lev=0.1,
    #     w_dbaasp=0.1,
    #     nearest_dbaasp= "nearest_dbaasp_weighted",
    #     group='Finetuned'
    # )

    # sorted_gpt = score_top20(
    #     gpt, gpt2, 
    #     top_n=100,
    #     w_activity=0.8,
    #     w_lev=0.1,
    #     w_dbaasp=0.1,
    #     nearest_dbaasp = "nearest_to_dbaasp",
    #     group='GPT'
    # )

    # lstm_sorted = score_top20(
    #     lstm, lstm2, 
    #     top_n=100,
    #     w_activity=0.8,
    #     w_lev=0.1,
    #     w_dbaasp=0.1,
    #     nearest_dbaasp= "nearest_to_dbaasp",
    #     group = "LSTM"
    # )

    sorted_gpt = score_top5(
        gpt, gpt2, 
        activity_col="log_MIC_ensemble_mean",
        std_col="log_MIC_ensemble_std",
        nearest_dbaasp="nearest_to_dbaasp",
        top_n=100,
        std_weight=0.5,
        group='GPT'
    )

    sorted_gpt.to_csv("data/top_gpt_peptides_mean.csv", index=False)
    print("saved csv to --> data/top_gpt_peptides_mean.csv")

    lstm_sorted = score_top5(
        lstm, lstm2, 
        activity_col="log_MIC_ensemble_mean",
        std_col="log_MIC_ensemble_std",
        nearest_dbaasp="nearest_to_dbaasp",
        top_n=100,
        std_weight=0.5,
        group = "LSTM"
    )
    lstm_sorted.to_csv("data/top_lstm_peptides_mean.csv", index=False)
    print("saved csv to --> data/top_lstm_peptides_mean.csv")

    selected = score_top5(
        s, s2, 
        activity_col="log_MIC_ensemble_mean",
        std_col="log_MIC_ensemble_std",
        nearest_dbaasp="nearest_dbaasp_weighted",
        top_n=100,
        std_weight=0.5,
        group="Finetuned")
    
    selected.to_csv("data/top_finetuned_peptides_mean.csv", index=False)
    print("saved csv to --> data/top_finetuned_peptides_mean.csv")


    combined = pd.concat([sorted_gpt[:5], lstm_sorted[:5], selected[:5]], ignore_index=True)
    combined.to_csv("data/top_selected_peptides_mean.csv", index=False)
    print("saved csv to --> data/top_selected_peptides_mean.csv")
    # print(selected[["Sequence", "log_MIC_ensemble_mean", "log_MIC_ensemble_std", "lev_min_weighted", "weighted_lev_to_dbaasp", "selection_score"]])
    # "min_pairwise_lev",