# Physiochemical Propety Sorting Criteria based on DBAASP 5th - 95th percentile boundaries for the following descriptors: 
# 1. len(sequence) 
# 2. molecular weight
# 3. Sequence Charge
# 4. Charge Density 
# 5. Hydrophobic Ratio
# 6. Aromaticity 
# 7. Boman Index 
# 8. Aliphatic Index
# 9. Isoelectric Point (PI) 


# To run 
# python src/filtering/sorting.py 
import numpy as np 
import pandas as pd
from modlamp.descriptors import GlobalDescriptor

def load_antibacterial(fasta_path):
    seqs = set()
    with open(fasta_path) as f:
        for line in f:
            line = line.strip().upper()
            if line and not line.startswith(">"):
                seqs.add(line)
    return seqs


def keep_canonical(seq, AA20):
    seq = seq.strip().upper() 
    return len(seq) > 0 and set(seq).issubset(AA20) 

def descriptors(file, AA20, outpath): 
    with open(file, 'r') as f: 
        sequences_raw = [seq.strip().upper() for seq in f if seq.strip()]

        sequences = []
        dropped = 0

        for s in sequences_raw:
            s2 = str(s).strip().upper()
            if keep_canonical(s2, AA20):
                sequences.append(s2)
            else:
                print(f"[descriptors] Dropped sequence: {s2}")
                dropped += 1
        if dropped > 0:
            print(f"[descriptors] Dropped {dropped} sequences with non-canonical residues.")
        
    desc = GlobalDescriptor(sequences)
    desc.calculate_all(amide=False)

    df = pd.DataFrame(desc.descriptor, columns=desc.featurenames)
    df.insert(0, "Sequence",sequences)
    if outpath:
        df.to_csv(outpath, index=False)
    print(f"\nSaved desc dataset --> {outpath}")
    return df, sequences 

def boundaries(df, lower=0.05, upper=0.95):
    num_column = df.select_dtypes(include="number")
    highest = num_column.max()
    lowest = num_column.min()
    upper_bound = num_column.quantile(q=upper, axis=0, method = 'single')
    lower_bound = num_column.quantile(q=lower, axis=0, method = 'single')

    return upper_bound, lower_bound, highest, lowest

def filtered(df, model, sequences, lower_bound, upper_bound, outpath_df, outpath_sequences, antibacterial_seqs=None):
    mask = np.ones(len(df), dtype=bool)

    wanted = [
        "Length",
        "MW",
        "Charge",
        "ChargeDensity",
        "HydrophRatio",
        "Aromaticity",
        "BomanInd",
        "AliphaticInd",
        "pI",
    ]

    for col in wanted:
        mask &= (df[col] >= lower_bound[col]) & (df[col] <= upper_bound[col])

    # Hard length bounds required by AMP Challenge 2027
    mask &= (df["Length"] >= 8) & (df["Length"] <= 50)

    df_filtered = df[mask].copy()

    if antibacterial_seqs:
        before = len(df_filtered)
        df_filtered = df_filtered[~df_filtered["Sequence"].isin(antibacterial_seqs)].copy()
        dropped = before - len(df_filtered)
        if dropped > 0:
            print(f"[{model}] Dropped {dropped} sequences identical to antibacterial reference.")

    # seqs_filtered = [s for s, keep in zip(sequences, mask) if keep]
    # df_filtered.insert(0, "Sequence", seqs_filtered)
    df_filtered.to_csv(outpath_df, index=False)

    # DF with Sequence and MIC column for ESM embedding 
    # Note: MIC set to 1 arbitrarily for all sequences as we are only
    # interested in the embeddings and not the activity values
    # (these will be predicted by MIC predictor)

    df_seq = df_filtered[["Sequence"]].copy()
    df_seq.insert(1, "MIC", 1)
    df_seq.to_csv(outpath_sequences, index=False)
    print("=" * 50)
    print(f"{model}")
    print(f"Retention % = {(df_filtered.shape[0] / df.shape[0] * 100):.2f}%")
    print("")
    print(f"Saved filtered desc dataset --> {outpath_df}")
    print(f"Saved filtered sequences dataset --> {outpath_sequences}")
    print("=" * 50)
    return df_filtered, mask
    
if __name__ == "__main__":
    AA20 = set('ACDEFGHIKLMNPQRSTVWY')

    antibacterial_seqs = load_antibacterial("data/antibacterial.fasta")
    print(f"Loaded {len(antibacterial_seqs)} antibacterial reference sequences.")

    # Caclulate descriptors for DBAASP reference dataset
    dbaasp_file = "data/databases/dbaasp/processed/DBAASP<30.txt"
    dbaasp_outpath = "results/filtering/dbaasp_desc.csv"

    dbaasp_df, dbaasp_sequences = descriptors(dbaasp_file, AA20, outpath=dbaasp_outpath)

    # Calculate DBAASP 5th - 95th percentile boundaries
    upper_bound, lower_bound, highest, lowest = boundaries(dbaasp_df, lower=0.05, upper=0.95)

    # Files for filtering
    gpt_file = "results/generated/gpt/gpt_unfiltered.csv"
    gpt_outpath = "results/filtering/gpt_desc_filtered.csv"
    gpt_sequences_outpath = "results/filtering/gpt_filtered_sequences.csv"

    lstm_file = "results/generated/lstm/lstm_unfiltered.csv"
    lstm_outpath = "results/filtering/lstm_desc_filtered.csv"
    lstm_sequences_outpath = "results/filtering/lstm_filtered_sequences.csv"

    finetuned_file = "results/generated/finetuned/finetuned_unfiltered.csv"
    finetuned_outpath = "results/filtering/finetuned_desc_filtered.csv"
    finetuned_sequences_outpath = "results/filtering/finetuned_filtered_sequences.csv"

    df_gpt, sequences_gpt = descriptors(gpt_file, AA20, outpath=None)
    df_lstm, sequences_lstm = descriptors(lstm_file, AA20, outpath=None)
    df_finetuned, sequences_finetuned = descriptors(finetuned_file, AA20, outpath=None)

    # Filter generated datasets based on DBAASP boundaries, then drop antibacterial matches
    df_gpt_filtered, mask = filtered(df_gpt, "gpt", sequences_gpt, lower_bound, upper_bound, gpt_outpath, gpt_sequences_outpath, antibacterial_seqs=antibacterial_seqs)
    df_lstm_filtered, mask = filtered(df_lstm, "lstm", sequences_lstm, lower_bound, upper_bound, lstm_outpath, lstm_sequences_outpath, antibacterial_seqs=antibacterial_seqs)
    df_finetuned_filtered, mask = filtered(df_finetuned, "finetuned", sequences_finetuned, lower_bound, upper_bound, finetuned_outpath, finetuned_sequences_outpath, antibacterial_seqs=antibacterial_seqs)
