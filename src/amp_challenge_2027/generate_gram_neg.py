import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

_GPT_CKPT      = "models/generation/gpt/gpt_ckpt.jld2"
_LSTM_CKPT     = "models/generation/lstm/lstm_ckpt.jld2"
_FINETUNE_CKPT = "models/generation/finetuned/finetuned_model_lowlr3.jld2"

_LIBRARY_SRC = ROOT / "selected" / "VINCI_library_50k.fasta"
_TOP_SRC     = ROOT / "selected" / "VINCI_library_top100.fasta"
_OUT_DIR     = ROOT / "gram_neg"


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
        ["bash", "workflow/run_pipeline.sh", "--skip_generate"],
        check=True,
    )

    # Write gram_neg/library.fasta (truncated to --n-sequences)
    lib_records = _parse_fasta(_LIBRARY_SRC)
    _write_fasta(lib_records[: args.n_sequences], _OUT_DIR / "library.fasta")
    print(f"gram_neg/library.fasta  — {min(len(lib_records), args.n_sequences)} sequences")

    # Write gram_neg/top.fasta (truncated to --top-k)
    top_records = _parse_fasta(_TOP_SRC)
    _write_fasta(top_records[: args.top_k], _OUT_DIR / "top.fasta")
    print(f"gram_neg/top.fasta      — {min(len(top_records), args.top_k)} sequences")


if __name__ == "__main__":
    main()
