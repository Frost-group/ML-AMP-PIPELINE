"""
verify_submission.py
====================
Local verifier for the AMP Challenge 2027 gram-negative submission.

Runs the same checks as the official challenge verifier (scripts/verify_submission.py)
without cloning the repository — useful for validating outputs before pushing.

Usage
-----
    # Verify existing outputs in gram_neg/
    python src/amp_challenge_2027/verify_submission.py

    # Generate fresh outputs then verify
    python src/amp_challenge_2027/verify_submission.py --generate

    # Also test reproducibility (generate twice, compare outputs byte-for-byte)
    python src/amp_challenge_2027/verify_submission.py --generate --reproduce

    # Check overlap with a reference antibacterial FASTA
    python src/amp_challenge_2027/verify_submission.py --antibacterial-fasta data/antibacterial.fasta

Or as a registered entry point:
    uv run verify_gram_neg [--generate] [--reproduce] [--antibacterial-fasta PATH]
"""

import argparse
import subprocess
import sys
from pathlib import Path

try:
    import Levenshtein
    _LEVENSHTEIN_AVAILABLE = True
except ImportError:
    _LEVENSHTEIN_AVAILABLE = False

ROOT = Path(__file__).resolve().parents[2]

STANDARD_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")
MIN_LENGTH   = 8
MAX_LENGTH   = 50
TOP_SIZE     = 100
LIBRARY_SIZE = 50_000

CATEGORY      = "generate_gram_neg"
OUT_DIR       = ROOT / CATEGORY
LIBRARY_FASTA = OUT_DIR / "library.fasta"
TOP_FASTA     = OUT_DIR / "top.fasta"


# ── FASTA I/O ─────────────────────────────────────────────────────────────────

def _read_fasta(path: Path) -> tuple[list[str], list[str]]:
    headers, sequences = [], []
    header, seq_parts = None, []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                headers.append(header)
                sequences.append("".join(seq_parts))
            header, seq_parts = line[1:], []
        else:
            seq_parts.append(line.upper())
    if header is not None:
        headers.append(header)
        sequences.append("".join(seq_parts))
    return headers, sequences


# ── Verification helpers ───────────────────────────────────────────────────────

def _verify_library(fasta_path: Path) -> set[str]:
    """Check count, alphabet, length bounds, and uniqueness of library.fasta."""
    headers, sequences = _read_fasta(fasta_path)
    errors: list[str] = []

    if not sequences:
        errors.append("FASTA file is empty — no sequences found.")
    elif len(sequences) != LIBRARY_SIZE:
        errors.append(f"Expected {LIBRARY_SIZE} sequences, got {len(sequences)}.")

    seen: set[str] = set()
    for i, (header, seq) in enumerate(zip(headers, sequences), start=1):
        if not header.strip():
            errors.append(f"Record {i}: missing header.")
        if not seq:
            errors.append(f"Record {i} ('{header}'): empty sequence.")
            continue
        invalid = set(seq) - STANDARD_AMINO_ACIDS
        if invalid:
            errors.append(
                f"Record {i} ('{header}'): invalid characters {sorted(invalid)}."
            )
        if len(seq) < MIN_LENGTH:
            errors.append(
                f"Record {i} ('{header}'): too short ({len(seq)} < {MIN_LENGTH})."
            )
        if len(seq) > MAX_LENGTH:
            errors.append(
                f"Record {i} ('{header}'): too long ({len(seq)} > {MAX_LENGTH})."
            )
        if seq in seen:
            errors.append(f"Record {i} ('{header}'): duplicate sequence.")
        seen.add(seq)

    if errors:
        raise ValueError(
            "Library verification failed:\n" + "\n".join(f"  - {e}" for e in errors)
        )
    return seen


def _verify_top(top_fasta: Path, full_sequences: set[str]) -> list[str]:
    """Check count, uniqueness, and membership in library for top.fasta."""
    _, top_sequences = _read_fasta(top_fasta)
    errors: list[str] = []

    if len(top_sequences) != TOP_SIZE:
        errors.append(f"Expected {TOP_SIZE} sequences, got {len(top_sequences)}.")

    seen: set[str] = set()
    for i, seq in enumerate(top_sequences, start=1):
        if seq not in full_sequences:
            errors.append(f"Record {i}: sequence not found in full library.")
        if seq in seen:
            errors.append(f"Record {i}: duplicate sequence.")
        seen.add(seq)

    if errors:
        raise ValueError(
            "Top-list verification failed:\n" + "\n".join(f"  - {e}" for e in errors)
        )
    return top_sequences


def _check_no_overlap(full_sequences: set[str], antibacterial: set[str]) -> None:
    overlap = full_sequences & antibacterial
    if overlap:
        raise ValueError(
            f"Overlap check failed: {len(overlap)} sequence(s) in antibacterial reference."
        )


def _check_similarity(
    top_sequences: list[str],
    antibacterial: set[str],
    threshold: float = 0.8,
) -> None:
    if not _LEVENSHTEIN_AVAILABLE:
        print("  [SKIP] python-Levenshtein not installed — skipping similarity check.")
        return
    for seq in top_sequences:
        for ref in antibacterial:
            if Levenshtein.ratio(seq, ref) > threshold:
                raise ValueError(
                    f"Similarity check failed: '{seq}' has similarity "
                    f"> {threshold} with reference '{ref}'."
                )


# ── Generation ────────────────────────────────────────────────────────────────

def _generate() -> None:
    subprocess.run(
        [sys.executable, "-m", "amp_challenge_2027.generate_gram_neg"],
        check=True,
        cwd=ROOT,
    )


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Local verifier for the AMP Challenge 2027 gram-negative submission.\n"
            "Runs the same checks as the official scripts/verify_submission.py "
            "without cloning the repository."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Run generate_gram_neg before verifying (regenerates gram_neg/ outputs).",
    )
    parser.add_argument(
        "--reproduce",
        action="store_true",
        help=(
            "After verifying, regenerate outputs a second time and confirm "
            "library.fasta and top.fasta are byte-identical."
        ),
    )
    parser.add_argument(
        "--antibacterial-fasta",
        type=Path,
        default=None,
        metavar="PATH",
        help="FASTA of known antibacterial sequences to check for overlap and top-list similarity.",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.8,
        metavar="T",
        help="Levenshtein similarity threshold for the top-list check (default: 0.8).",
    )
    args = parser.parse_args()

    step = 1

    if args.generate:
        print(f"[{step}] Generating outputs ({CATEGORY})…")
        _generate()
        step += 1

    for fasta, label in [(LIBRARY_FASTA, "library.fasta"), (TOP_FASTA, "top.fasta")]:
        if not fasta.exists():
            print(
                f"ERROR: {fasta} not found. "
                "Run with --generate or run generate_gram_neg first.",
                file=sys.stderr,
            )
            sys.exit(1)

    print(f"[{step}] Verifying library ({LIBRARY_FASTA.relative_to(ROOT)})…")
    full_sequences = _verify_library(LIBRARY_FASTA)
    print(f"       {len(full_sequences):,} sequences — OK")
    step += 1

    print(f"[{step}] Verifying top-list ({TOP_FASTA.relative_to(ROOT)})…")
    top_sequences = _verify_top(TOP_FASTA, full_sequences)
    print(f"       {len(top_sequences)} sequences, all present in library — OK")
    step += 1

    if args.antibacterial_fasta is not None:
        ab_path = args.antibacterial_fasta
        if not ab_path.exists():
            print(f"WARNING: --antibacterial-fasta {ab_path} not found; skipping overlap checks.")
        else:
            _, ab_seqs = _read_fasta(ab_path)
            ab_set = set(ab_seqs)

            print(f"[{step}] Checking library overlap with {ab_path}…")
            _check_no_overlap(full_sequences, ab_set)
            print("       No overlap — OK")
            step += 1

            print(
                f"[{step}] Checking top-list similarity "
                f"(threshold {args.similarity_threshold})…"
            )
            _check_similarity(top_sequences, ab_set, threshold=args.similarity_threshold)
            print(f"       All similarities ≤ {args.similarity_threshold} — OK")
            step += 1

    if args.reproduce:
        print(f"[{step}] Reproducibility check — regenerating…")
        library_snapshot = LIBRARY_FASTA.read_bytes()
        top_snapshot = TOP_FASTA.read_bytes()
        _generate()
        if LIBRARY_FASTA.read_bytes() != library_snapshot:
            raise ValueError(
                "Reproducibility check failed: library.fasta differs between runs."
            )
        if TOP_FASTA.read_bytes() != top_snapshot:
            raise ValueError(
                "Reproducibility check failed: top.fasta differs between runs."
            )
        print("       Both files match — OK")

    print(f"\nAll checks passed. Submission is valid for category '{CATEGORY}'.")


if __name__ == "__main__":
    main()
