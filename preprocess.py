#!/usr/bin/env python3
"""Preprocess peptide sequences and 3D PDB structures into DGL graphs and node features for ToxGIN.

Key fixes over the initial release:
1. Removed hardcoded `.cuda()` calls (respects CPU/GPU `device`).
2. Dynamic ESM2 `max_length` so peptides > 58 aa are not silently truncated and mismatched against PDB graphs.
3. Supports leak-free global AAindex1 scaling across the 20 standard amino acids (`--aaindex-norm global`,
   recommended for new training) as well as legacy per-peptide MinMax scaling (`--aaindex-norm per_peptide`,
   required when reproducing inference with the originally released Google Drive checkpoint `model/best_model.pth`).
4. Safe PDB parsing (first chain / primary alt_loc / insertion-aware residue grouping / residue validation).
5. Saves `manifest.json` alongside `dgl_graph.bin` so `GraphDataset` can verify exact graph-to-sequence alignment.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from biopandas.pdb import PandasPdb
from sklearn.preprocessing import MinMaxScaler
from transformers import AutoConfig, AutoModel, AutoTokenizer

import dgl

AA_MAP: Dict[str, str] = {
    "VAL": "V", "PRO": "P", "ASN": "N", "GLU": "E", "ASP": "D",
    "ALA": "A", "THR": "T", "SER": "S", "LEU": "L", "LYS": "K",
    "GLY": "G", "GLN": "Q", "ILE": "I", "PHE": "F", "CYS": "C",
    "TRP": "W", "ARG": "R", "TYR": "Y", "HIS": "H", "MET": "M",
}


def load_sequence_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load sequence CSV with or without a leading unnamed index column."""
    df = pd.read_csv(csv_path)
    if "sequence" not in df.columns:
        raise ValueError(f"'sequence' column not found in {csv_path}. Found columns: {list(df.columns)}")
    if df.columns[0].startswith("Unnamed") or df.columns[0] == "":
        df = df.drop(columns=[df.columns[0]])
    df = df.reset_index(drop=True)
    df["sequence"] = df["sequence"].astype(str).str.strip().str.upper()
    return df


def load_aaindex1(file_path: str | Path, norm_mode: str = "global") -> Dict[str, np.ndarray]:
    """Load 553 NaN-free AAindex1 descriptors.

    - `global`: scales each of the 553 physicochemical rows to [0, 1] across the 20 standard amino acids once.
      This preserves cross-peptide comparability with zero train/test leakage.
    - `per_peptide`: returns raw AAindex values so `extract_features` can apply legacy per-peptide MinMax scaling.
    """
    aaindex1_df = pd.read_csv(file_path, index_col="Description").astype(np.float32)
    if norm_mode == "global":
        row_min = aaindex1_df.min(axis=1)
        row_max = aaindex1_df.max(axis=1)
        denom = (row_max - row_min).replace(0.0, 1.0)
        aaindex1_df = aaindex1_df.sub(row_min, axis=0).div(denom, axis=0)
    elif norm_mode != "per_peptide":
        raise ValueError(f"Unsupported norm_mode={norm_mode!r}; expected 'global' or 'per_peptide'.")
    return {aa: aaindex1_df[aa].values.astype(np.float32) for aa in aaindex1_df.columns}


def extract_features(sequence: str, aaindex_dict: Dict[str, np.ndarray], norm_mode: str = "global") -> np.ndarray:
    """Map each amino acid in `sequence` to its 553-d AAindex1 vector."""
    feat_dim = len(next(iter(aaindex_dict.values())))
    features = []
    for aa in sequence:
        if aa in aaindex_dict:
            features.append(aaindex_dict[aa])
        else:
            raise ValueError(f"Non-standard residue {aa!r} in sequence {sequence!r} is missing from AAindex1.")
    arr = np.asarray(features, dtype=np.float32)
    if norm_mode == "per_peptide":
        scaler = MinMaxScaler()
        arr = scaler.fit_transform(arr).astype(np.float32)
    assert arr.shape == (len(sequence), feat_dim)
    return arr


def parse_pdb_residues(pdb_path: str | Path) -> Tuple[str, np.ndarray]:
    """Read a single-chain peptide PDB and return (sequence, residue_centroid_coords)."""
    atom_df = PandasPdb().read_pdb(str(pdb_path)).df["ATOM"]
    if atom_df.empty:
        raise ValueError(f"No ATOM records found in PDB file: {pdb_path}")

    # Restrict to the first chain and primary alternate conformation if multiple exist.
    if "chain_id" in atom_df.columns:
        first_chain = atom_df["chain_id"].iloc[0]
        atom_df = atom_df[atom_df["chain_id"] == first_chain]
    if "alt_loc" in atom_df.columns:
        atom_df = atom_df[atom_df["alt_loc"].isin(["", " ", "A"])]

    group_cols = ["residue_number", "insertion"] if "insertion" in atom_df.columns else ["residue_number"]
    residue_df = (
        atom_df.groupby(group_cols, as_index=False, sort=False)
        .agg({"residue_name": "first", "x_coord": "mean", "y_coord": "mean", "z_coord": "mean"})
    )
    if "residue_number" in residue_df.columns:
        sort_cols = ["residue_number", "insertion"] if "insertion" in residue_df.columns else ["residue_number"]
        residue_df = residue_df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    letters = residue_df["residue_name"].map(AA_MAP)
    if letters.isna().any():
        bad = residue_df.loc[letters.isna(), "residue_name"].unique().tolist()
        raise ValueError(f"Unsupported residue name(s) {bad} in {pdb_path}")

    pdb_seq = "".join(letters.tolist())
    coords = residue_df[["x_coord", "y_coord", "z_coord"]].to_numpy(dtype=np.float32)
    return pdb_seq, coords


def generate_graph(coords: np.ndarray, threshold: float = 8.0) -> dgl.DGLGraph:
    """Build contact graph from residue centroid coordinates (note: distance < threshold includes self-loops)."""
    all_diffs = np.expand_dims(coords, axis=1) - np.expand_dims(coords, axis=0)
    distance = np.sqrt(np.sum(np.power(all_diffs, 2), axis=-1))
    adj = distance < threshold
    u, v = np.nonzero(adj)
    return dgl.graph((torch.from_numpy(u), torch.from_numpy(v)), num_nodes=coords.shape[0])


def load_esm_encoder(model_name: str, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    config = AutoConfig.from_pretrained(model_name, output_hidden_states=True)
    config.hidden_dropout = 0.0
    config.hidden_dropout_prob = 0.0
    config.attention_dropout = 0.0
    config.attention_probs_dropout_prob = 0.0
    encoder = AutoModel.from_pretrained(model_name, config=config).to(device).eval()
    return tokenizer, encoder


def seq_encode(
    seq: str,
    tokenizer,
    encoder,
    device: torch.device,
    max_length: int | None = None,
) -> np.ndarray:
    """Encode a peptide sequence into per-residue ESM2 embeddings of shape (L, hidden_dim)."""
    spaced_seq = " ".join(list(seq))
    eff_max_len = max_length if max_length is not None else (len(seq) + 2)
    inputs = tokenizer.encode_plus(
        spaced_seq,
        return_tensors=None,
        add_special_tokens=True,
        max_length=eff_max_len,
        padding=False,
        truncation=True,
    )
    inputs = {k: torch.tensor(v, dtype=torch.long, device=device).unsqueeze(0) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = encoder(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
    last_hidden_states = outputs[0]
    encoded_seq = last_hidden_states[inputs["attention_mask"].bool()][1:-1]
    return encoded_seq.cpu().numpy().astype(np.float32)


def preprocess_split(
    csv_path: str | Path,
    structures_dir: str | Path,
    out_dir: str | Path,
    aaindex_path: str | Path,
    tokenizer,
    encoder,
    device: torch.device,
    esm_model: str,
    threshold: float = 8.0,
    aaindex_norm: str = "global",
    max_length: int | None = None,
) -> None:
    df = load_sequence_csv(csv_path)
    structures_dir = Path(structures_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    aaindex_dict = load_aaindex1(aaindex_path, norm_mode=aaindex_norm)
    graphs = []
    manifest_records = []

    for row_idx, row in df.iterrows():
        seq = row["sequence"]
        pdb_path = structures_dir / f"{seq}.pdb"
        if not pdb_path.exists():
            raise FileNotFoundError(
                f"Structure file not found for row {row_idx}: {pdb_path}. "
                f"Please place predicted PDB structures named '<sequence>.pdb' inside {structures_dir}."
            )
        pdb_seq, coords = parse_pdb_residues(pdb_path)
        if pdb_seq != seq:
            print(f"[WARNING] Row {row_idx}: PDB sequence ({pdb_seq}) != CSV sequence ({seq}); using PDB sequence.")

        graph = generate_graph(coords, threshold=threshold)
        encoded_pdb_seq = seq_encode(pdb_seq, tokenizer, encoder, device, max_length=max_length)
        aaindex_feats = extract_features(pdb_seq, aaindex_dict, norm_mode=aaindex_norm)

        if encoded_pdb_seq.shape[0] != aaindex_feats.shape[0] or encoded_pdb_seq.shape[0] != graph.num_nodes():
            raise RuntimeError(
                f"Length mismatch for row {row_idx} ({seq}): "
                f"ESM2={encoded_pdb_seq.shape[0]}, AAindex={aaindex_feats.shape[0]}, Graph={graph.num_nodes()}. "
                f"Avoid truncating ESM2 below len(pdb_seq)+2."
            )

        node_feats = np.concatenate([encoded_pdb_seq, aaindex_feats], axis=-1).astype(np.float32)
        graphs.append(graph)
        np.savez_compressed(out_dir / f"{seq}.npz", wildtype_seq=node_feats)
        manifest_records.append({"row_index": int(row_idx), "sequence": seq, "length": len(pdb_seq)})

    dgl.save_graphs(str(out_dir / "dgl_graph.bin"), graphs)
    manifest = {
        "csv_path": str(csv_path),
        "structures_dir": str(structures_dir),
        "esm_model": esm_model,
        "threshold_angstrom": threshold,
        "aaindex_norm": aaindex_norm,
        "num_samples": len(graphs),
        "records": manifest_records,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Preprocessed {len(graphs)} peptides from {csv_path} -> {out_dir}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Preprocess ToxGIN peptide sequences and PDB structures.")
    parser.add_argument("--split", choices=["all", "train", "test", "custom"], default="all")
    parser.add_argument("--csv", type=str, default=None, help="CSV path (required when --split custom).")
    parser.add_argument("--structures-dir", type=str, default=None, help="PDB folder (required when --split custom).")
    parser.add_argument("--out-dir", type=str, default=None, help="Output folder (required when --split custom).")
    parser.add_argument("--aaindex", type=str, default="aaindex1.csv")
    parser.add_argument("--esm-model", type=str, default="facebook/esm2_t36_3B_UR50D")
    parser.add_argument("--threshold", type=float, default=8.0)
    parser.add_argument(
        "--aaindex-norm",
        choices=["global", "per_peptide"],
        default="global",
        help="Use 'global' (default, leak-free) for new training, or 'per_peptide' for legacy checkpoint compatibility.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="Optional hard cap on ESM2 token length (default: dynamic len(seq)+2 to prevent truncation mismatch).",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tokenizer, encoder = load_esm_encoder(args.esm_model, device)
    print(f"ESM2 encoder loaded: {args.esm_model}")

    if args.split == "custom":
        if not (args.csv and args.structures_dir and args.out_dir):
            raise ValueError("--split custom requires --csv, --structures-dir, and --out-dir.")
        jobs = [(args.csv, args.structures_dir, args.out_dir)]
    else:
        jobs = []
        if args.split in ("all", "test"):
            jobs.append((args.csv or "test_sequence.csv", args.structures_dir or "test_structures", args.out_dir or "test_dataset"))
        if args.split in ("all", "train"):
            jobs.append((args.csv or "train_sequence.csv", args.structures_dir or "train_structures", args.out_dir or "train_dataset"))

    for csv_path, struct_dir, out_dir in jobs:
        preprocess_split(
            csv_path=csv_path,
            structures_dir=struct_dir,
            out_dir=out_dir,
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
