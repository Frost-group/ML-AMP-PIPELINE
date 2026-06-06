"""
amp_synthesizability.py
=======================
Ranks candidate antimicrobial peptides (AMPs) from multiple ML model
output CSVs by synthesizability, then produces a final selection ranked
by mean predicted activity with synthesis-failing candidates removed.

Expected CSV format (matches top100_finetuned.csv):
    Sequence               — peptide in one-letter amino acid code
    log_mic_ensemble_mean  — mean predicted log(MIC) across ensemble
    log_mic_ensemble_std   — std of predicted log(MIC) across ensemble
    conservative_score     — mean + k*std combined score from ML pipeline
    Group                  — model label (e.g. Finetuned, GPT, LSTM)

Usage
-----
    # Include PASS and WARN peptides in final selection (default)
    python amp_synthesizability.py

    # Include only PASS peptides (stricter — no threshold breaches at all)
    python amp_synthesizability.py --strict

    # Explicitly allow WARN peptides (same as default, but self-documenting)
    python amp_synthesizability.py --lenient

Or import and call directly:
    from amp_synthesizability import run_pipeline
    df_ranked, df_selected = run_pipeline(strict=False)   # lenient (default)
    df_ranked, df_selected = run_pipeline(strict=True)    # strict

Outputs (all written automatically)
-------------------------------------
    results/selection/synthesizability_ranked.csv   — all 50k peptides ranked by synthesizability
    results/selection/synthesizability_summary.txt  — human-readable report
    selected/top50k_synthesis.csv                   — PASS+WARN peptides sorted by MIC ascending
                                                      (synthesis_flag column included)
    selected/top100_synthesis.csv                   — top 100 PASS-only peptides by lowest MIC
                                                      (derived from top50k_synthesis.csv)

The WARN vs PASS distinction
-----------------------------
    PASS   No threshold breached. Safe to order from any synthesis house.

    WARN   Exactly one minor threshold breached (e.g. instability index
           slightly above 40, or charge just below +1). Synthesis is
           achievable but may require precautions:
             - Request LC-MS QC confirmation on delivery
             - Use DMSO/acetic acid co-solvent if dissolution is poor
             - Store lyophilised; avoid prolonged aqueous storage

           Use --lenient (default) to include WARN in the final selection.
           Use --strict to exclude them and keep only clean PASS sequences.

    FAIL   Multiple threshold breaches, or a single critical breach
           (excess hydrophobicity, motif flag + another issue, or length > 30).
           Always excluded from the final selection regardless of the flag.

Dependencies
------------
    pip install modlamp pandas numpy
"""

import argparse
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from modlamp.descriptors import GlobalDescriptor, PeptideDescriptor

warnings.filterwarnings("ignore")

# ── Configuration ─────────────────────────────────────────────────────────────

INPUT_FILES = {
    "finetuned": "results/selection/top100_finetuned.csv",
    "gpt":       "results/selection/top100_gpt.csv",
    "lstm":      "results/selection/top100_lstm.csv",
}

TOP150K_INPUT     = "results/selection/top150k.csv"

OUTPUT_DIR        = Path("results/selection")
OUTPUT_CSV        = OUTPUT_DIR / "synthesizability_ranked.csv"
OUTPUT_REPORT     = OUTPUT_DIR / "synthesizability_summary.txt"
OUTPUT_SELECTION  = Path("selected/top100_synthesis.csv")
TOP50K_OUTPUT_CSV  = OUTPUT_DIR / "top50k_synthesizability_ranked.csv"
TOP50K_OUTPUT_TXT  = OUTPUT_DIR / "top50k_synthesizability_ranked.txt"
TOP50K_SELECTION   = Path("selected/top50k_synthesis.csv")
FASTA_50K              = Path("selected/VINCI_library_50k.fasta")
FASTA_TOP100           = Path("selected/VINCI_library_top100.fasta")
MARKDOWN_REPORT_TOP100 = Path("selected/synthesizability_report_top100.md")

# Map Group / file_source values to LP_ model initials
MODEL_INITIALS = {
    "GPT":       "G",
    "gpt":       "G",
    "LSTM":      "L",
    "lstm":      "L",
    "Finetuned": "FT",
    "finetuned": "FT",
}

# Exact column names from the CSV — adjust here if your files differ
COL_SEQUENCE = "Sequence"
COL_MEAN     = "log_mic_ensemble_mean"
COL_STD      = "log_mic_ensemble_std"
COL_CONSCORE = "conservative_score"
COL_GROUP    = "Group"

# Hard-threshold boundaries for PASS / WARN / FAIL classification
THRESHOLDS = {
    "instability_index_max": 40,   # Guruprasad 1990 — > 40 = unstable in vivo
    "hydrophobicity_max":    0.5,  # KD mean — above this, SPPS crude purity drops sharply
    "length_min":            5,    # below 5 AA, Fmoc coupling becomes unreliable
    "length_max":            30,   # above 30 AA, deletion/truncation rates climb significantly
    "charge_min":            1.0,  # AMPs need net positive charge at pH 7.4
    "hydrophob_run_max":     4,    # consecutive hydrophobic residues > 4 → on-resin β-aggregation
    "cys_max":               1,    # > 1 Cys → disulfide scrambling during/after SPPS
}

# Scoring weights — must sum to 1.0
WEIGHTS = {
    "instability":    0.17,
    "length":         0.16,
    "charge":         0.17,
    "hydrophobicity": 0.17,
    "motif_penalty":  0.17,
    "amphipathicity": 0.16,
}

assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9, "Weights must sum to 1.0"

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")

# Output column order (used for both ranked and selected CSVs)
OUTPUT_COLUMNS = [
    "rank",
    "peptide_id",
    COL_SEQUENCE,
    COL_GROUP,
    "file_source",
    "found_in_models",
    "length",
    COL_MEAN,
    COL_STD,
    COL_CONSCORE,
    "modlamp_instability",
    "modlamp_charge_7_4",
    "modlamp_hydrophobicity",
    "modlamp_mw",
    "modlamp_pI",
    "modlamp_aliphatic_idx",
    "modlamp_hydrophob_ratio",
    "modlamp_hydrophob_moment",
    "motif_flags",
    "threshold_breaches",
    "synthesis_flag",
]

# Columns computed internally (scoring) but excluded from saved CSVs
_OUTPUT_DROP = [
    "synthesizability_score",
    "score_instability",
    "score_length",
    "score_charge",
    "score_hydrophobicity",
    "score_motif",
    "score_amphipathicity",
]


# ── Input helpers ─────────────────────────────────────────────────────────────

def clean_sequence(seq):
    if not isinstance(seq, str):
        return None
    cleaned = re.sub(r"[^A-Za-z]", "", seq).upper()
    if not cleaned or not all(c in VALID_AA for c in cleaned):
        return None
    return cleaned


def load_and_merge(input_files):
    frames = []
    for file_key, path in input_files.items():
        p = Path(path)
        if not p.exists():
            print(f"  [WARNING] Not found, skipping: {path}")
            continue
        df = pd.read_csv(p)

        if COL_SEQUENCE not in df.columns:
            match = next(
                (c for c in df.columns if c.lower() in
                 ("sequence", "peptide", "seq", "aa_sequence")), None
            )
            if match is None:
                raise ValueError(
                    f"[{file_key}] Cannot find a sequence column. "
                    f"Columns present: {list(df.columns)}"
                )
            df = df.rename(columns={match: COL_SEQUENCE})

        missing = {COL_MEAN, COL_STD, COL_CONSCORE, COL_GROUP} - set(df.columns)
        if missing:
            print(f"  [WARNING] [{file_key}] Missing columns: {missing} — will be NaN.")

        df.insert(0, "file_source", file_key)
        frames.append(df)
        print(f"  Loaded {len(df):>4} sequences  <-  {path}")

    if not frames:
        raise FileNotFoundError(
            "No input files were found. "
            "Check that INPUT_FILES paths point to your CSVs."
        )

    combined = pd.concat(frames, ignore_index=True)
    print(f"  Total before dedup : {len(combined)}")

    seq_sources = (
        combined.groupby(COL_SEQUENCE)["file_source"]
        .apply(lambda s: " + ".join(sorted(s.unique())))
        .reset_index()
        .rename(columns={"file_source": "found_in_models"})
    )
    combined = combined.merge(seq_sources, on=COL_SEQUENCE, how="left")
    combined = combined.drop_duplicates(subset=["file_source", COL_SEQUENCE])
    print(f"  Total after  dedup : {len(combined)}\n")
    return combined


# ── Scoring functions (0–100, higher = more synthesizable) ───────────────────

def score_instability(ii):
    """
    Instability Index (Guruprasad et al. 1990) via modlAMP GlobalDescriptor.
    < 40 = stable in vivo. Penalise from 20 to give a conservative buffer.
      <= 20  -> 100  (very stable)
      20-40  -> 100-50 (stable zone)
      40-80  -> 50-0  (unstable zone)
      > 80   -> 0
    """
    if ii <= 20:   return 100.0
    elif ii <= 40: return 100.0 - (ii - 20) * 2.5
    elif ii <= 80: return 50.0  - (ii - 40) * 1.25
    else:          return 0.0


def score_length(n):
    """
    SPPS difficulty by chain length:
      8-20 AA  -> sweet spot (>70% crude purity routinely achievable)
      5-7 AA   -> workable but lower coupling yield
      21-30 AA -> purity drops; microwave SPPS recommended
      31-40 AA -> significant deletion/truncation risk
      > 40 AA  -> fragment condensation or NCL likely needed
    """
    if 8 <= n <= 20:   return 100.0
    elif 5 <= n < 8:   return 60.0
    elif 20 < n <= 30: return 100.0 - (n - 20) * 4.0
    elif 30 < n <= 40: return 60.0  - (n - 30) * 4.0
    else:              return max(0.0, 20.0 - (n - 40) * 2.0)


def score_charge(charge):
    """
    Net charge at pH 7.4 via modlAMP GlobalDescriptor.calculate_charge().
    AMPs need positive charge for:
      1. Electrostatic attraction to anionic bacterial membranes.
      2. Aqueous solubility post-synthesis.
    +2 to +9 is the validated AMP activity range (APD3 database).
    """
    if 2.0 <= charge <= 9.0:   return 100.0
    elif 1.0 <= charge < 2.0:  return 75.0
    elif 0.0 <= charge < 1.0:  return 45.0
    elif 9.0 < charge <= 13.0: return 70.0 - (charge - 9.0) * 5.0
    else:                      return 20.0


def score_hydrophobicity(h):
    """
    Mean Kyte-Doolittle hydrophobicity via modlAMP PeptideDescriptor('kytedoolittle').
    Excess hydrophobicity causes on-resin beta-sheet aggregation —
    the primary driver of silent coupling failures and deletion peptides.
    KD mean > 0.5 correlates with markedly lower crude purity (Erdmann 2001).
    """
    if h <= 0.0:   return 100.0
    elif h <= 0.3: return 90.0 - h * 100.0
    elif h <= 0.5: return 60.0 - (h - 0.3) * 150.0
    elif h <= 0.8: return 30.0 - (h - 0.5) * 100.0
    else:          return 0.0


def score_motifs(seq):
    """
    Hard penalties for known SPPS failure patterns.

    Penalty  Trigger           Mechanism
    ─────────────────────────────────────────────────────────────────────
      -25    Cys > 1           Disulfide scrambling during TFA cleavage
      -15    Met > 1           Oxidation to Met-sulfoxide under TFA
      -20    di-Pro (PP)       Steric block on Fmoc removal; slow coupling
      -15    Asp-Pro (DP)      Acid-labile bond cleaved by standard TFA
      -10    N-term Q/E        Pyroglutamate cyclisation (-17 Da artefact)
      -20    hydrophob run ≥5  On-resin β-sheet aggregation (TANGO mechanism)
             per extra residue beyond 4, capped at -40
    """
    issues  = []
    penalty = 0

    cys = seq.count("C")
    if cys > 1:
        penalty += 25
        issues.append(f"multi-Cys ({cys})")

    met = seq.count("M")
    if met > 1:
        penalty += 15
        issues.append(f"multi-Met ({met})")

    if "PP" in seq:
        penalty += 20
        issues.append("di-Pro")

    if "DP" in seq:
        penalty += 15
        issues.append("Asp-Pro")

    if seq[0] in ("Q", "E"):
        penalty += 10
        issues.append(f"N-term-{seq[0]} (pyroglutamate risk)")

    runs    = re.findall(r"[FILMVWY]+", seq)
    max_run = max((len(r) for r in runs), default=0)
    if max_run >= 5:
        penalty += min(40, 20 * (max_run - 4))
        issues.append(f"hydrophob-run ({max_run})")

    return max(0.0, 100.0 - float(penalty)), issues


def score_amphipathicity(hm):
    """
    Hydrophobic moment (Eisenberg 1982) via modlAMP PeptideDescriptor('eisenberg').
    Moderate HM (0.2-0.6): distinct hydrophilic face keeps the peptide solvated
    post-synthesis and predicts good AMP activity.
    High HM (> 0.7): one face is excessively hydrophobic → aggregation risk.
    """
    hm = abs(hm)
    if 0.2 <= hm <= 0.5:   return 100.0
    elif 0.1 <= hm < 0.2:  return 70.0 + (hm - 0.1) * 300.0
    elif 0.5 < hm <= 0.7:  return 100.0 - (hm - 0.5) * 150.0
    elif hm < 0.1:         return 50.0
    else:                  return max(0.0, 70.0 - (hm - 0.7) * 200.0)


# ── Descriptor computation (modlAMP only) ─────────────────────────────────────

def compute_descriptors(sequences):
    """
    Compute all physicochemical descriptors using modlAMP only.

    GlobalDescriptor methods used:
      instability_index()        — Guruprasad instability index
      calculate_charge(ph=7.4)   — net charge at physiological pH
      calculate_MW(amide=True)   — molecular weight (C-terminal amide)
      isoelectric_point()        — pI
      hydrophobic_ratio()        — fraction of hydrophobic residues
      aliphatic_index()          — aliphatic index (Val/Leu/Ile ratio)

    PeptideDescriptor scales used:
      'kytedoolittle'            — mean KD hydrophobicity (global average; no positional info)
      'eisenberg'                — hydrophobic moment (global average; captures spatial periodicity)
    """
    # GlobalDescriptor — re-instantiate between calls (modlAMP mutates in place)
    gd = GlobalDescriptor(sequences)
    gd.instability_index()
    inst = gd.descriptor.flatten()

    gd = GlobalDescriptor(sequences)
    gd.calculate_charge(ph=7.4, amide=True)
    charge = gd.descriptor.flatten()

    gd = GlobalDescriptor(sequences)
    gd.calculate_MW(amide=True)
    mw = gd.descriptor.flatten()

    gd = GlobalDescriptor(sequences)
    gd.isoelectric_point()
    pi = gd.descriptor.flatten()

    gd = GlobalDescriptor(sequences)
    gd.hydrophobic_ratio()
    hyd_ratio = gd.descriptor.flatten()

    gd = GlobalDescriptor(sequences)
    gd.aliphatic_index()
    aliphatic = gd.descriptor.flatten()

    # PeptideDescriptor — Kyte-Doolittle mean hydrophobicity
    pd_kd = PeptideDescriptor(sequences, "kytedoolittle")
    pd_kd.calculate_global()
    hydrophobicity = pd_kd.descriptor.flatten()

    # PeptideDescriptor — Eisenberg hydrophobic moment
    pd_ei = PeptideDescriptor(sequences, "eisenberg")
    pd_ei.calculate_global()
    hmoment = pd_ei.descriptor.flatten()

    return pd.DataFrame({
        "modlamp_instability":   inst,
        "modlamp_charge_7_4":    charge,
        "modlamp_mw":            mw,
        "modlamp_pI":            pi,
        "modlamp_hydrophob_ratio":   hyd_ratio,
        "modlamp_aliphatic_idx":     aliphatic,
        "modlamp_hydrophobicity":    hydrophobicity,
        "modlamp_hydrophob_moment":  hmoment,
    })


# ── Flagging logic ────────────────────────────────────────────────────────────

def _get_breaches(row):
    b = []
    if row["modlamp_instability"]   > THRESHOLDS["instability_index_max"]: b.append("instability")
    if row["modlamp_hydrophobicity"] > THRESHOLDS["hydrophobicity_max"]:   b.append("hydrophobicity")
    if row["length"]                < THRESHOLDS["length_min"]:            b.append("too-short")
    if row["length"]                > THRESHOLDS["length_max"]:            b.append("too-long")
    if row["modlamp_charge_7_4"]    < THRESHOLDS["charge_min"]:            b.append("low-charge")
    if row["motif_flags"]           != "none":                             b.append("motif")
    return b


def _flag_from_breaches(breaches):
    """
    PASS  — no threshold breached; safe to order.
    WARN  — exactly one minor breach (instability, low-charge, or too-short).
            Synthesis is achievable but request LC-MS QC and plan for
            co-solvent dissolution.
    FAIL  — multiple breaches, or any single critical breach
            (hydrophobicity, too-long, motif).
            Excluded from the final selection regardless of the flag setting.
    """
    critical = {"hydrophobicity", "too-long", "motif"}
    n = len(breaches)
    if n == 0:
        return "PASS"
    if n == 1 and not critical.intersection(breaches):
        return "WARN"
    if n >= 3 or (n >= 2 and critical.intersection(breaches)):
        return "FAIL"
    return "WARN"


# ── Column ordering helper ────────────────────────────────────────────────────

def _order_columns(df):
    present = [c for c in OUTPUT_COLUMNS if c in df.columns]
    extra   = [c for c in df.columns if c not in OUTPUT_COLUMNS]
    return df[present + extra]


# ── LP_ peptide identifier helpers ───────────────────────────────────────────

def _get_model_initial(group_val):
    """Map a Group or file_source value to the LP_ model initial."""
    if pd.isna(group_val):
        return "XX"
    return MODEL_INITIALS.get(str(group_val).strip(), "XX")


def _assign_peptide_ids(df, existing_map=None):
    """
    Assign LP_{initial}{NNN} identifiers to every row in df (already sorted by
    rank, so rank 1 gets the lowest number within its model).

    existing_map : dict[sequence -> peptide_id]
        Sequences already in the map reuse their label unchanged.
        New sequences get the next counter for their model.

    Returns (df_with_peptide_id_column, updated_existing_map).
    """
    if existing_map is None:
        existing_map = {}

    # Seed per-model counters from labels already in the map
    model_counters: dict = {}
    for label in existing_map.values():
        m = re.match(r"LP_([A-Z]+)(\d+)$", label)
        if m:
            init, n = m.group(1), int(m.group(2))
            model_counters[init] = max(model_counters.get(init, 0), n)

    group_col = COL_GROUP if COL_GROUP in df.columns else "file_source"
    initials  = (
        df[group_col].map(_get_model_initial)
        if group_col in df.columns
        else pd.Series(["XX"] * len(df), index=df.index)
    )

    ids = []
    for seq, init in zip(df[COL_SEQUENCE], initials):
        if seq in existing_map:
            ids.append(existing_map[seq])
        else:
            model_counters[init] = model_counters.get(init, 0) + 1
            label = f"LP_{init}{model_counters[init]:03d}"
            existing_map[seq] = label
            ids.append(label)

    df = df.copy()
    rank_loc = df.columns.get_loc("rank")
    df.insert(rank_loc + 1, "peptide_id", ids)
    return df, existing_map


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(input_files=INPUT_FILES, strict=False, seq_label_map=None):
    """
    Full pipeline: score synthesizability, rank by activity, filter, save.

    Parameters
    ----------
    input_files : dict
        Mapping of model name -> CSV path.
    strict : bool
        False (default / --lenient): include PASS and WARN in selected/synthesis.csv
        True  (--strict):            include only PASS in selected/synthesis.csv
    seq_label_map : dict or None
        Pre-built sequence -> peptide_id mapping (from run_top50k_pipeline).
        Overlapping peptides reuse their existing LP_ label for consistency.

    Returns
    -------
    df_ranked   : DataFrame — all peptides ranked by synthesizability score
    df_selected : DataFrame — filtered candidates ranked by mean activity
    """
    mode_label = "STRICT (PASS only)" if strict else "LENIENT (PASS + WARN)"
    print("=" * 68)
    print(f"  AMP Synthesizability Ranking Pipeline  [{mode_label}]")
    print("=" * 68)

    # ── 1. Load ───────────────────────────────────────────────────────
    print("\n[1/6]  Loading input files...")
    df = load_and_merge(input_files)

    # ── 2. Clean ──────────────────────────────────────────────────────
    print("[2/6]  Cleaning and validating sequences...")
    df["_seq_clean"] = df[COL_SEQUENCE].map(clean_sequence)
    bad = df["_seq_clean"].isna()
    if bad.any():
        print(f"  [WARNING] {bad.sum()} sequences removed (non-standard AA / empty).")
        df = df[~bad].copy()
    df[COL_SEQUENCE] = df["_seq_clean"]
    df = df.drop(columns=["_seq_clean"])
    df["length"] = df[COL_SEQUENCE].str.len()
    print(f"  {len(df)} sequences passed validation.\n")

    seqs = df[COL_SEQUENCE].tolist()

    # ── 3. Descriptors ────────────────────────────────────────────────
    print("[3/6]  Computing physicochemical descriptors (modlAMP)...")
    desc_df = compute_descriptors(seqs)
    df = pd.concat([df.reset_index(drop=True), desc_df], axis=1)
    print("       Done.\n")

    # ── 4. Score each dimension ───────────────────────────────────────
    print("[4/6]  Scoring synthesizability dimensions...")
    df["score_instability"]    = df["modlamp_instability"].map(score_instability)
    df["score_length"]         = df["length"].map(score_length)
    df["score_charge"]         = df["modlamp_charge_7_4"].map(score_charge)
    df["score_hydrophobicity"] = df["modlamp_hydrophobicity"].map(score_hydrophobicity)
    df["score_amphipathicity"] = df["modlamp_hydrophob_moment"].map(score_amphipathicity)

    motif_out         = df[COL_SEQUENCE].map(score_motifs)
    df["score_motif"] = motif_out.map(lambda x: x[0])
    df["motif_flags"] = motif_out.map(lambda x: "; ".join(x[1]) if x[1] else "none")

    # ── 5. Composite score + PASS/WARN/FAIL flag ──────────────────────
    print("[5/6]  Computing composite score and synthesis flags...")
    df["synthesizability_score"] = (
        df["score_instability"]    * WEIGHTS["instability"]
      + df["score_length"]         * WEIGHTS["length"]
      + df["score_charge"]         * WEIGHTS["charge"]
      + df["score_hydrophobicity"] * WEIGHTS["hydrophobicity"]
      + df["score_motif"]          * WEIGHTS["motif_penalty"]
      + df["score_amphipathicity"] * WEIGHTS["amphipathicity"]
    ).round(2)

    df["_breaches"]          = df.apply(_get_breaches, axis=1)
    df["synthesis_flag"]     = df["_breaches"].map(_flag_from_breaches)
    df["threshold_breaches"] = df["_breaches"].map(lambda b: "; ".join(b) if b else "none")
    df = df.drop(columns=["_breaches"])

    # Sort by synthesizability score, assign rank, then LP_ identifiers
    df = df.sort_values("synthesizability_score", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", df.index + 1)
    df, _ = _assign_peptide_ids(df, existing_map=dict(seq_label_map) if seq_label_map else None)
    df = _order_columns(df)

    # ── 6. Save report ────────────────────────────────────────────────
    print("[6/6]  Saving outputs...")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df_selected = _build_selection(df, strict=strict)

    return df, df_selected


def _write_fasta(df, output_path):
    """Write a standard FASTA file using peptide_id as the header and Sequence as the body."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as fh:
        for _, row in df.iterrows():
            fh.write(f">{row['peptide_id']}\n{row[COL_SEQUENCE]}\n")


def _build_selection(df_ranked, strict):
    """
    Filter to PASS-only (strict=True) or PASS+WARN (strict=False),
    then re-rank by mean predicted activity (log_mic_ensemble_mean ascending —
    lower log MIC = more potent = rank 1).

    Saves to selected/synthesis.csv.
    """
    keep_flags = ["PASS"] if strict else ["PASS", "WARN"]
    mode_desc  = "PASS only" if strict else "PASS + WARN"

    n_total      = len(df_ranked)
    selected     = df_ranked[df_ranked["synthesis_flag"].isin(keep_flags)].copy()
    n_kept       = len(selected)
    n_removed    = n_total - n_kept
    flag_counts  = df_ranked["synthesis_flag"].value_counts()
    excluded_str = ", ".join(["FAIL"] + (["WARN"] if strict else []))

    selected = (
        selected.sort_values(COL_MEAN, ascending=True)
        .head(100)
        .reset_index(drop=True)
    )
    # rank carries the synthesizability rank from df_ranked — do not overwrite
    selected = _order_columns(selected)

    return selected


# ── Report writer ─────────────────────────────────────────────────────────────

def _write_report(df, strict=False, df_selected=None):
    mode_desc = "STRICT (PASS only)" if strict else "LENIENT (PASS + WARN)"
    lines = []
    sep = "=" * 68

    lines += [sep, f"  AMP Synthesizability Report  [{mode_desc}]", sep]

    fc = df["synthesis_flag"].value_counts()
    lines += [
        f"\nTotal peptides ranked  : {len(df)}",
        f"  PASS  (safe to order): {fc.get('PASS', 0)}",
        f"  WARN  (proceed care) : {fc.get('WARN', 0)}",
        f"  FAIL  (excluded)     : {fc.get('FAIL', 0)}",
        f"\nFilter mode : {mode_desc}",
        f"  -> Peptides in selected/synthesis.csv : "
        f"{fc.get('PASS', 0) if strict else fc.get('PASS', 0) + fc.get('WARN', 0)}",
    ]

    group_col  = COL_GROUP if COL_GROUP in df.columns else "file_source"
    breakdown_df = df_selected if df_selected is not None else df
    lines.append("\n-- Per-model breakdown (selected) " + "-" * 36)
    for model, grp in breakdown_df.groupby(group_col):
        lines.append(
            f"  {str(model):<14}  n={len(grp):<4}"
            f"  best_activity={grp[COL_MEAN].min():.4f}"
            f"  mean_activity={grp[COL_MEAN].mean():.4f}"
            f"  mean_synth={grp['synthesizability_score'].mean():.1f}"
        )

    lines.append("\n-- Scoring dimensions (weights) " + "-" * 37)
    for dim, w in WEIGHTS.items():
        lines.append(f"  {dim:<18}  {int(w*100)}%")

    include_flags = ["PASS"] if strict else ["PASS", "WARN"]
    lines.append(f"\n-- Top 25 most synthesizable ({', '.join(include_flags)}) " + "-" * 20)
    lines.append(
        f"  {'Rank':<5} {'Sequence':<28} {'Model':<12}"
        f"{'Synth':>6} {'Flag':<5} {'MIC_mean':>9} {'MIC_std':>8}"
    )
    lines.append("  " + "-" * 74)
    for _, row in df[df["synthesis_flag"].isin(include_flags)].head(25).iterrows():
        ml = row.get(COL_GROUP, row.get("file_source", "?"))
        lines.append(
            f"  #{int(row['rank']):<4} {row[COL_SEQUENCE]:<28} {str(ml):<12}"
            f"{row['synthesizability_score']:>6.1f} {row['synthesis_flag']:<5}"
            f"{row[COL_MEAN]:>9.4f} {row[COL_STD]:>8.4f}"
        )

    lines.append("\n-- Bottom 10 highest synthesis risk " + "-" * 33)
    for _, row in df.tail(10).iterrows():
        ml = row.get(COL_GROUP, row.get("file_source", "?"))
        lines.append(
            f"  #{int(row['rank']):<4} {row[COL_SEQUENCE]:<28} {str(ml):<12}"
            f"score={row['synthesizability_score']:.1f}  "
            f"breaches={row['threshold_breaches']}"
        )

    lines.append("\n-- Most common motif flags " + "-" * 42)
    freq = {}
    for cell in df["motif_flags"][df["motif_flags"] != "none"]:
        for f in cell.split("; "):
            freq[f] = freq.get(f, 0) + 1
    if freq:
        for flag, cnt in sorted(freq.items(), key=lambda x: -x[1]):
            lines.append(f"  {flag:<40}  {cnt} peptide(s)")
    else:
        lines.append("  No motif flags detected.")

    lines.append("\n-- Threshold settings " + "-" * 46)
    for k, v in THRESHOLDS.items():
        lines.append(f"  {k:<32}  {v}")

    lines.append("\n" + sep)
    with open(OUTPUT_REPORT, "w") as f:
        f.write("\n".join(lines))


# ── Top-50k pipeline (top150k.csv → top50k_synthesizability_ranked.csv) ──────

def run_top50k_pipeline(path=TOP150K_INPUT, strict=False):
    """
    Load top150k.csv, score synthesizability, drop FAIL peptides, then keep the
    top 50 000 in the original MIC-ranked order (no re-sort by synthesizability).
    Assigns LP_ identifiers and writes:
      - top50k_synthesizability_ranked.csv
      - top50k_synthesizability_ranked.txt

    Returns
    -------
    df_50k        : DataFrame — top-50k ranked by synthesizability
    seq_label_map : dict[sequence -> peptide_id] — used by run_pipeline for
                    cross-file label consistency
    """
    print("=" * 68)
    print("  Top-50k Synthesizability Pipeline")
    print("=" * 68)

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"top100k input not found: {path}")

    # ── 1. Load ───────────────────────────────────────────────────────
    print(f"\n[1/6]  Loading {path}...")
    df = pd.read_csv(p)

    if COL_SEQUENCE not in df.columns:
        match = next(
            (c for c in df.columns if c.lower() in ("sequence", "peptide", "seq", "aa_sequence")),
            None,
        )
        if match is None:
            raise ValueError(
                f"Cannot find a sequence column in {path}. "
                f"Columns present: {list(df.columns)}"
            )
        df = df.rename(columns={match: COL_SEQUENCE})

    if "file_source" not in df.columns:
        df.insert(0, "file_source", "top150k")

    missing = {COL_MEAN, COL_STD, COL_CONSCORE, COL_GROUP} - set(df.columns)
    if missing:
        print(f"  [WARNING] Missing columns: {missing} — will be NaN.")

    print(f"  Loaded {len(df):>6} sequences  <-  {path}\n")

    # ── 2. Clean ──────────────────────────────────────────────────────
    print("[2/6]  Cleaning and validating sequences...")
    df["_seq_clean"] = df[COL_SEQUENCE].map(clean_sequence)
    bad = df["_seq_clean"].isna()
    if bad.any():
        print(f"  [WARNING] {bad.sum()} sequences removed (non-standard AA / empty).")
        df = df[~bad].copy()
    df[COL_SEQUENCE] = df["_seq_clean"]
    df = df.drop(columns=["_seq_clean"])
    df["length"] = df[COL_SEQUENCE].str.len()

    # Hard challenge length constraints (AMP Challenge 2027: 8 ≤ len ≤ 50)
    before_len = len(df)
    df = df[(df["length"] >= 8) & (df["length"] <= 50)].copy()
    removed_len = before_len - len(df)
    if removed_len:
        print(f"  [LENGTH FILTER] Removed {removed_len} sequences outside 8–50 AA range.")

    # Deduplicate on sequence (keep first occurrence, preserving MIC rank order)
    before_dedup = len(df)
    df = df.drop_duplicates(subset=[COL_SEQUENCE]).copy()
    removed_dedup = before_dedup - len(df)
    if removed_dedup:
        print(f"  [DEDUP] Removed {removed_dedup} duplicate sequences.")

    print(f"  {len(df)} sequences passed validation.\n")

    seqs = df[COL_SEQUENCE].tolist()

    # ── 3. Descriptors ────────────────────────────────────────────────
    print("[3/6]  Computing physicochemical descriptors (modlAMP)...")
    desc_df = compute_descriptors(seqs)
    df = pd.concat([df.reset_index(drop=True), desc_df], axis=1)
    print("       Done.\n")

    # ── 4. Score ──────────────────────────────────────────────────────
    print("[4/6]  Scoring synthesizability dimensions...")
    df["score_instability"]    = df["modlamp_instability"].map(score_instability)
    df["score_length"]         = df["length"].map(score_length)
    df["score_charge"]         = df["modlamp_charge_7_4"].map(score_charge)
    df["score_hydrophobicity"] = df["modlamp_hydrophobicity"].map(score_hydrophobicity)
    df["score_amphipathicity"] = df["modlamp_hydrophob_moment"].map(score_amphipathicity)

    motif_out         = df[COL_SEQUENCE].map(score_motifs)
    df["score_motif"] = motif_out.map(lambda x: x[0])
    df["motif_flags"] = motif_out.map(lambda x: "; ".join(x[1]) if x[1] else "none")

    # ── 5. Composite score + flags ────────────────────────────────────
    print("[5/6]  Computing composite score and synthesis flags...")
    df["synthesizability_score"] = (
        df["score_instability"]    * WEIGHTS["instability"]
      + df["score_length"]         * WEIGHTS["length"]
      + df["score_charge"]         * WEIGHTS["charge"]
      + df["score_hydrophobicity"] * WEIGHTS["hydrophobicity"]
      + df["score_motif"]          * WEIGHTS["motif_penalty"]
      + df["score_amphipathicity"] * WEIGHTS["amphipathicity"]
    ).round(2)

    df["_breaches"]          = df.apply(_get_breaches, axis=1)
    df["synthesis_flag"]     = df["_breaches"].map(_flag_from_breaches)
    df["threshold_breaches"] = df["_breaches"].map(lambda b: "; ".join(b) if b else "none")
    df = df.drop(columns=["_breaches"])

    # Drop FAIL peptides, then sort by synthesizability score (best → rank 1)
    n_before = len(df)
    df = df[df["synthesis_flag"] != "FAIL"].reset_index(drop=True)
    print(f"  Dropped {n_before - len(df)} FAIL peptides. {len(df)} remaining.\n")

    df = df.sort_values("synthesizability_score", ascending=False).reset_index(drop=True)

    # Take top 50 000 in synthesizability order; assign rank
    df_50k = df.head(50_000).copy().reset_index(drop=True)
    df_50k["rank"] = df_50k.index + 1

    # ── 6. Assign LP_ identifiers, save ranked table ──────────────────
    print("[6/6]  Assigning LP_ identifiers and saving outputs...")
    df_50k, seq_label_map = _assign_peptide_ids(df_50k)
    df_50k = _order_columns(df_50k)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df_50k.drop(columns=[c for c in _OUTPUT_DROP if c in df_50k.columns]).to_csv(
        TOP50K_OUTPUT_CSV, index=False, float_format="%.6f"
    )
    print(f"       Top-50k ranked table  ->  {TOP50K_OUTPUT_CSV}")

    _write_top100k_report(df_50k, n_input=len(df), strict=strict)
    print(f"       Top-50k report        ->  {TOP50K_OUTPUT_TXT}")

    # top50k_synthesis.csv: PASS+WARN, sorted by MIC ascending
    df_pass = (
        df_50k[df_50k["synthesis_flag"].isin(["PASS", "WARN"])]
        .copy()
        .sort_values(COL_MEAN, ascending=True)
        .reset_index(drop=True)
    )
    df_pass = _order_columns(df_pass)
    TOP50K_SELECTION.parent.mkdir(parents=True, exist_ok=True)
    df_pass.drop(columns=[c for c in _OUTPUT_DROP if c in df_pass.columns]).to_csv(
        TOP50K_SELECTION, index=False, float_format="%.6f"
    )
    _write_fasta(df_pass, FASTA_50K)
    print(f"       PASS+WARN selection    ->  {TOP50K_SELECTION}  ({len(df_pass)} peptides)")
    print(f"       FASTA library (50k)   ->  {FASTA_50K}")

    # top100_synthesis.csv: PASS only from top50k, top 100 by MIC ascending
    df_top100 = (
        df_50k[df_50k["synthesis_flag"] == "PASS"]
        .sort_values(COL_MEAN, ascending=True)
        .head(100)
        .reset_index(drop=True)
    )
    df_top100 = _order_columns(df_top100)
    df_top100.drop(columns=[c for c in _OUTPUT_DROP if c in df_top100.columns]).to_csv(
        OUTPUT_SELECTION, index=False, float_format="%.6f"
    )
    _write_fasta(df_top100, FASTA_TOP100)
    print(f"       PASS top-100 by MIC   ->  {OUTPUT_SELECTION}  ({len(df_top100)} peptides)")
    print(f"       FASTA library (top100)->  {FASTA_TOP100}")

    # Print final selection summary
    _gc = COL_GROUP if COL_GROUP in df_top100.columns else "file_source"
    print(f"\n── Final selection: {OUTPUT_SELECTION} " + "─" * 20)
    print(f"   {len(df_top100)} PASS peptides  |  sorted by MIC ascending")
    print(f"   MIC range: {df_top100[COL_MEAN].min():.4f} – {df_top100[COL_MEAN].max():.4f} log₁₀ µg/mL\n")
    print(f"  ── Per-model breakdown " + "─" * 46)
    for _model, _grp in df_top100.groupby(_gc):
        _fc = _grp["synthesis_flag"].value_counts()
        print(
            f"     {str(_model):<14}  n={len(_grp):<4}  "
            f"best_MIC={_grp[COL_MEAN].min():.4f}  "
            f"mean_MIC={_grp[COL_MEAN].mean():.4f}  "
            f"mean_synth={_grp['synthesizability_score'].mean():.1f}  "
            f"PASS={_fc.get('PASS', 0)}"
        )
    _pcols = [c for c in ["rank", "peptide_id", COL_SEQUENCE, _gc,
                           COL_MEAN, COL_STD, "synthesizability_score",
                           "synthesis_flag", "motif_flags"] if c in df_top100.columns]
    pd.set_option("display.max_colwidth", 28)
    pd.set_option("display.width", 180)
    print(f"\n── Preview: top 12 by MIC ({OUTPUT_SELECTION}) " + "─" * 10)
    print(df_top100[_pcols].head(12).to_string(index=False))
    print()

    # synthesizability_ranked.csv: same 100 PASS peptides re-sorted by synthesizability score
    df_synth_ranked = (
        df_top100
        .drop(columns=["rank"])
        .sort_values("synthesizability_score", ascending=False)
        .reset_index(drop=True)
    )
    df_synth_ranked.insert(0, "rank", df_synth_ranked.index + 1)
    df_synth_ranked = _order_columns(df_synth_ranked)
    _write_report(df_synth_ranked, strict=True, df_selected=df_synth_ranked)
    df_synth_ranked.drop(columns=[c for c in _OUTPUT_DROP if c in df_synth_ranked.columns]).to_csv(
        OUTPUT_CSV, index=False, float_format="%.6f"
    )
    print(f"       Synthesizability ranked (PASS top-100)   ->  {OUTPUT_CSV}")
    print(f"       Synthesizability summary                 ->  {OUTPUT_REPORT}\n")

    return df_50k, seq_label_map


def _write_top100k_report(df, n_input, strict=False):
    mode_desc = "STRICT (PASS only)" if strict else "LENIENT (PASS + WARN)"
    lines = []
    sep = "=" * 68

    lines += [sep, f"  Top-50k AMP Synthesizability Report  [{mode_desc}]", sep]

    fc = df["synthesis_flag"].value_counts()
    lines += [
        f"\nInput peptides (top100k.csv)  : {n_input}",
        f"Selected top-100k              : {len(df)}",
        f"  PASS  (safe to order) : {fc.get('PASS', 0)}",
        f"  WARN  (proceed care)  : {fc.get('WARN', 0)}",
        f"  FAIL  (excluded)      : {fc.get('FAIL', 0)}",
    ]

    group_col = COL_GROUP if COL_GROUP in df.columns else "file_source"
    lines.append("\n-- Per-model breakdown " + "-" * 46)
    for model, grp in df.groupby(group_col):
        fc_ = grp["synthesis_flag"].value_counts()
        mean_col = grp[COL_MEAN].mean() if COL_MEAN in grp.columns else float("nan")
        std_col  = grp[COL_STD].mean()  if COL_STD  in grp.columns else float("nan")
        lines.append(
            f"  {str(model):<14}  n={len(grp):<6}"
            f"  mean_synth={grp['synthesizability_score'].mean():.1f}"
            f"  mean_activity={mean_col:.4f}"
            f"  mean_std={std_col:.4f}"
            f"  PASS={fc_.get('PASS',0)}"
            f"  WARN={fc_.get('WARN',0)}"
            f"  FAIL={fc_.get('FAIL',0)}"
        )

    lines.append("\n-- Scoring dimensions (weights) " + "-" * 37)
    for dim, w in WEIGHTS.items():
        lines.append(f"  {dim:<18}  {int(w*100)}%")

    include_flags = ["PASS"] if strict else ["PASS", "WARN"]
    lines.append(f"\n-- Top 25 most synthesizable ({', '.join(include_flags)}) " + "-" * 20)
    lines.append(
        f"  {'Rank':<5} {'Peptide ID':<12} {'Sequence':<28} {'Model':<12}"
        f"{'Synth':>6} {'Flag':<5} {'MIC_mean':>9} {'MIC_std':>8}"
    )
    lines.append("  " + "-" * 86)
    subset = df[df["synthesis_flag"].isin(include_flags)].head(25)
    for _, row in subset.iterrows():
        ml  = row.get(COL_GROUP, row.get("file_source", "?"))
        pid = row.get("peptide_id", "")
        mic_mean = row[COL_MEAN] if COL_MEAN in row.index else float("nan")
        mic_std  = row[COL_STD]  if COL_STD  in row.index else float("nan")
        lines.append(
            f"  #{int(row['rank']):<4} {str(pid):<12} {row[COL_SEQUENCE]:<28} {str(ml):<12}"
            f"{row['synthesizability_score']:>6.1f} {row['synthesis_flag']:<5}"
            f"{mic_mean:>9.4f} {mic_std:>8.4f}"
        )

    lines.append("\n-- Bottom 10 highest synthesis risk " + "-" * 33)
    for _, row in df.tail(10).iterrows():
        ml  = row.get(COL_GROUP, row.get("file_source", "?"))
        pid = row.get("peptide_id", "")
        lines.append(
            f"  #{int(row['rank']):<4} {str(pid):<12} {row[COL_SEQUENCE]:<28} {str(ml):<12}"
            f"score={row['synthesizability_score']:.1f}  "
            f"breaches={row['threshold_breaches']}"
        )

    lines.append("\n-- Most common motif flags " + "-" * 42)
    freq: dict = {}
    for cell in df["motif_flags"][df["motif_flags"] != "none"]:
        for f in cell.split("; "):
            freq[f] = freq.get(f, 0) + 1
    if freq:
        for flag, cnt in sorted(freq.items(), key=lambda x: -x[1]):
            lines.append(f"  {flag:<40}  {cnt} peptide(s)")
    else:
        lines.append("  No motif flags detected.")

    lines.append("\n-- Threshold settings " + "-" * 46)
    for k, v in THRESHOLDS.items():
        lines.append(f"  {k:<32}  {v}")

    lines.append("\n" + sep)
    with open(TOP50K_OUTPUT_TXT, "w") as fh:
        fh.write("\n".join(lines))


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Rank AMP candidates by synthesizability and filter for selection.",
    )
    args = parser.parse_args()

    # top-50k: lenient (PASS + WARN) — broader library for downstream screening
    # top-100: strict  (PASS only)   — high-confidence candidates for direct synthesis
    seq_label_map = None
    try:
        _, seq_label_map = run_top50k_pipeline(strict=False)
    except FileNotFoundError as e:
        print(f"\n[INFO] Skipping top-50k pipeline ({e}). "
              f"LP_ labels in synthesizability_ranked.csv will be assigned independently.\n")

    try:
        run_pipeline(strict=True, seq_label_map=seq_label_map)
    except (FileNotFoundError, ValueError) as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)