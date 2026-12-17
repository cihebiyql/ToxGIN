#!/usr/bin/env python3
"""Preprocess new peptide sequences and PDB structures for ToxGIN inference.

Fixes over the initial release:
1. Removed hardcoded personal Windows path (`D:\\AA_work\\esm2_t36_3B_UR50D`); defaults to HuggingFace `facebook/esm2_t36_3B_UR50D`.
2. Aligned default output directory to `test_dataset` (matching `README.md`, `predict.py`, and `predict.ipynb`).
3. Removed `.cuda()` hardcoding and fixed `max_length=60` truncation mismatch for peptides > 58 aa.
4. Defaults `--aaindex-norm` to `per_peptide` for exact feature parity with the originally released checkpoint
   `model/best_model.pth` (pass `--aaindex-norm global` when running inference with a newly retrained model).
"""

from __future__ import annotations

import argparse
import torch

from preprocess import load_esm_encoder, preprocess_split


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess peptide inputs for ToxGIN inference.")
    parser.add_argument("--csv", type=str, default="test_sequence.csv", help="Input CSV with a 'sequence' column.")
    parser.add_argument("--structures-dir", type=str, default="test_structures", help="Directory containing <sequence>.pdb files.")
    parser.add_argument("--out-dir", type=str, default="test_dataset", help="Output directory for dgl_graph.bin and .npz features.")
    parser.add_argument("--aaindex", type=str, default="aaindex1.csv")
    parser.add_argument("--esm-model", type=str, default="facebook/esm2_t36_3B_UR50D")
    parser.add_argument("--threshold", type=float, default=8.0)
    parser.add_argument(
        "--aaindex-norm",
        choices=["per_peptide", "global"],
        default="per_peptide",
        help="Use 'per_peptide' (default) for the released Google Drive checkpoint, or 'global' for newly retrained models.",
    )
    parser.add_argument("--max-length", type=int, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    tokenizer, encoder = load_esm_encoder(args.esm_model, device)
    print(f"ESM2 encoder loaded: {args.esm_model}")

    preprocess_split(
        csv_path=args.csv,
        structures_dir=args.structures_dir,
        out_dir=args.out_dir,
        aaindex_path=args.aaindex,
        tokenizer=tokenizer,
        encoder=encoder,
        device=device,
        esm_model=args.esm_model,
        threshold=args.threshold,
        aaindex_norm=args.aaindex_norm,
        max_length=args.max_length,
    )


if __name__ == "__main__":
    main()
