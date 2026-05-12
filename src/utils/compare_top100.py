# compare_top100.py
#
# Check that two sets of top-100 CSVs are equivalent.
#
# Usage:
#   python src/utils/compare_top100.py \
#       --a_dir results/selection \
#       --b_dir results/selection \
#       --a_prefix 1_top100 \
#       --b_prefix top100
#
# Both order-sensitive (exact) and order-insensitive (set) equality are checked
# separately so the report tells you *how* they differ if they do.

import argparse
import sys
import numpy as np
import pandas as pd

MODELS = ["finetuned", "gpt", "lstm"]
NUMERIC_ATOL = 1e-6


def compare(path_a: str, path_b: str, model: str) -> bool:
    print(f"\n{'='*60}")
    print(f"  {model.upper()}")
    print(f"  A: {path_a}")
    print(f"  B: {path_b}")
    print(f"{'='*60}")

    try:
        a = pd.read_csv(path_a)
        b = pd.read_csv(path_b)
    except FileNotFoundError as e:
        print(f"  MISSING FILE: {e}")
        return False

    ok = True

    # --- shape ---
    if a.shape != b.shape:
        print(f"  FAIL  shape: A={a.shape}  B={b.shape}")
        ok = False
    else:
        print(f"  ok    shape: {a.shape}")

    # --- columns ---
    if list(a.columns) != list(b.columns):
        print(f"  FAIL  columns: A={list(a.columns)}")
        print(f"                 B={list(b.columns)}")
        ok = False
    else:
        print(f"  ok    columns: {list(a.columns)}")

    if not ok:
        return False

    # --- sequence set equality (order-insensitive) ---
    set_a = set(a["Sequence"])
    set_b = set(b["Sequence"])
    only_a = set_a - set_b
    only_b = set_b - set_a

    if only_a or only_b:
        print(f"  FAIL  sequence sets differ")
        if only_a:
            print(f"        only in A ({len(only_a)}): {sorted(only_a)[:5]}")
        if only_b:
            print(f"        only in B ({len(only_b)}): {sorted(only_b)[:5]}")
        ok = False
    else:
        print(f"  ok    sequence sets identical ({len(set_a)} sequences)")

    # --- row order ---
    if list(a["Sequence"]) != list(b["Sequence"]):
        first_diff = next(i for i, (x, y) in enumerate(zip(a["Sequence"], b["Sequence"])) if x != y)
        print(f"  FAIL  row order differs (first mismatch at row {first_diff})")
        ok = False
    else:
        print(f"  ok    row order identical")
    a = a.set_index("Sequence")
    b = b.set_index("Sequence")

    # --- numeric columns ---
    numeric_cols = [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c])]
    for col in numeric_cols:
        try:
            close = np.allclose(a[col].values, b[col].values, atol=NUMERIC_ATOL, equal_nan=True)
        except Exception as e:
            print(f"  FAIL  {col}: comparison error — {e}")
            ok = False
            continue

        if not close:
            diff = np.abs(a[col].values - b[col].values)
            print(f"  FAIL  {col}: max_abs_diff={diff.max():.3e}  mean_diff={diff.mean():.3e}")
            ok = False
        else:
            print(f"  ok    {col}: values match (atol={NUMERIC_ATOL:.0e})")

    # --- categorical columns ---
    cat_cols = [c for c in a.columns if c not in numeric_cols]
    for col in cat_cols:
        if list(a[col]) != list(b[col]):
            mismatches = [(i, va, vb) for i, (va, vb) in enumerate(zip(a[col], b[col])) if va != vb]
            print(f"  FAIL  {col}: {len(mismatches)} mismatches  first={mismatches[0]}")
            ok = False
        else:
            print(f"  ok    {col}: identical")

    print(f"\n  RESULT: {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    parser = argparse.ArgumentParser(description="Compare two sets of top-100 CSVs.")
    parser.add_argument("--a_dir",    default="results/selection")
    parser.add_argument("--b_dir",    default="results/selection")
    parser.add_argument("--a_prefix", default="1_top100",
                        help="Filename prefix for set A  (e.g. '1_top100'  → 1_top100_gpt.csv)")
    parser.add_argument("--b_prefix", default="top100",
                        help="Filename prefix for set B  (e.g. 'top100'    → top100_gpt.csv)")
    parser.add_argument("--models",   nargs="+", default=MODELS,
                        help="Which models to check (default: finetuned gpt lstm)")
    args = parser.parse_args()

    results = {}
    for model in args.models:
        path_a = f"{args.a_dir}/{args.a_prefix}_{model}.csv"
        path_b = f"{args.b_dir}/{args.b_prefix}_{model}.csv"
        results[model] = compare(path_a, path_b, model)

    print(f"\n{'='*60}")
    print("  SUMMARY")
    print(f"{'='*60}")
    all_pass = True
    for model, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"  {status}  {model}")
        all_pass = all_pass and passed

    print(f"\n  Overall: {'ALL PASS' if all_pass else 'SOME FAILURES'}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
