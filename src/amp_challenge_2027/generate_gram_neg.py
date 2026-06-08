"""Install dependencies

```bash
uv sync
```
Run

```bash
uv run generate_gram_neg
```

This runs the full pipeline and writes:

| Output | Contents |
|---|---|
| `generate_gram_neg/library.fasta` | 50,000 unique AMP candidates |
| `generate_gram_neg/top.fasta` | Top-100 ranked sequences |

To skip generation, comment out lines 89-100
"""

import argparse
import csv
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

_STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


def _is_valid(seq: str, min_len: int = 8, max_len: int = 50) -> bool:
    return min_len <= len(seq) <= max_len and all(c in _STANDARD_AA for c in seq)

_GPT_CKPT      = "models/generation/gpt/gpt_ckpt.jld2"
_LSTM_CKPT     = "models/generation/lstm/lstm_ckpt.jld2"
_FINETUNE_CKPT = "models/generation/finetuned/finetuned_model_lowlr3.jld2"

_LIBRARY_SRC  = ROOT / "selected" / "VINCI_library_50k.fasta"
_TOP_SRC      = ROOT / "selected" / "VINCI_library_top100.fasta"
_TOP150K_SRC  = ROOT / "results"  / "selection" / "top150k.csv"
_OUT_DIR      = ROOT / "generate_gram_neg"


def _parse_fasta(path: Path) -> list[tuple[str, str]]:
    records, header, seq_lines = [], None, []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip()
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(seq_lines)))
                header, seq_lines = line[1:], []
            elif line:
                seq_lines.append(line)
    if header is not None:
        records.append((header, "".join(seq_lines)))
    return records


def _write_fasta(records: list[tuple[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for header, seq in records:
            fh.write(f">{header}\n{seq}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate gram-negative AMP candidates (E. coli MIC-guided)."
    )
    parser.add_argument("--n-sequences", type=int, default=50_000,
                        help="Number of sequences in the output library (default: 50000)")
    parser.add_argument("--top-k",       type=int, default=100,
                        help="Number of top-ranked sequences to output (default: 100)")
    parser.add_argument("--seed",         type=int, default=42,
                        help="Random seed for generation (default: 42)")
    parser.add_argument("--length",       type=int, default=50,
                        help="Maximum generated sequence length (default: 50)")
    args = parser.parse_args()

    os.chdir(ROOT)

    # Step 1 — Julia generation.
    # run_pipeline.sh does not forward --seed / --N / --max_len, so call Julia directly.
    # Generate ~5× n_sequences per model; physicochemical filtering retains ~40%.
    n_gen = max(args.n_sequences * 4, 50_000)
    subprocess.run(
        [
            "julia", "--project=.", "src/generation/run_generation.jl",
            "--gpt_ckpt",      _GPT_CKPT,
            "--lstm_ckpt",     _LSTM_CKPT,
            "--finetune_ckpt", _FINETUNE_CKPT,
            "--N",       str(n_gen),
            "--seed",    str(args.seed),
            "--max_len", str(args.length),
        ],
        check=True,
    )

    # Steps 2–7 — filter → embed → MIC predict → select → synthesizability.
    # run_pipeline.sh is used unchanged; --skip_generate skips the generation step
    # that was already run above with the correct seed/length/N.
    subprocess.run(
        ["bash", "workflow/run_pipeline.sh",
         "--skip_generate"],
        check=True,
    )

    # Write generate_gram_neg/top.fasta — top-k from synthesizability+activity selection.
    top_records = [r for r in _parse_fasta(_TOP_SRC) if _is_valid(r[1])][: args.top_k]
    if len(top_records) < args.top_k:
        raise RuntimeError(
            f"Insufficient top-k candidates: needed {args.top_k}, "
            f"got {len(top_records)} from {_TOP_SRC}."
        )
    _write_fasta(top_records, _OUT_DIR / "top.fasta")
    print(f"generate_gram_neg/top.fasta      — {len(top_records)} sequences")

    # Write generate_gram_neg/library.fasta — pin top-k first, fill from 50k pool,
    # fall back to top150k.csv for any remaining slots.
    lib_seen: set[str] = set()
    library_records: list[tuple[str, str]] = []

    for h, s in top_records:
        if s not in lib_seen:
            library_records.append((h, s))
            lib_seen.add(s)

    for h, s in _parse_fasta(_LIBRARY_SRC):
        if len(library_records) >= args.n_sequences:
            break
        if _is_valid(s) and s not in lib_seen:
            library_records.append((h, s))
            lib_seen.add(s)

    if len(library_records) < args.n_sequences and _TOP150K_SRC.exists():
        with open(_TOP150K_SRC, newline="") as fh:
            reader = csv.DictReader(fh)
            for i, row in enumerate(reader, start=1):
                if len(library_records) >= args.n_sequences:
                    break
                s = row.get("Sequence", "").strip().upper()
                if _is_valid(s) and s not in lib_seen:
                    library_records.append((f"top150k_{i}", s))
                    lib_seen.add(s)

    if len(library_records) < args.n_sequences:
        raise RuntimeError(
            f"Insufficient library sequences: needed {args.n_sequences}, "
            f"got {len(library_records)}. "
            "Re-run generation with a larger pool or check pipeline outputs."
        )
    _write_fasta(library_records, _OUT_DIR / "library.fasta")
    print(f"generate_gram_neg/library.fasta  — {len(library_records)} sequences")


if __name__ == "__main__":
    main()
