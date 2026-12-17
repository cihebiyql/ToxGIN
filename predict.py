#!/usr/bin/env python3
"""Inference script for ToxGIN.

Key fixes over the initial release:
1. Aligned default paths with `README.md`, `predict.ipynb`, and Google Drive folders
   (`--data-dir test_dataset`, `--model model/best_model.pth`).
2. Added `map_location=device` to `torch.load` so inference works on CPU-only machines.
3. Supports both indexed CSVs (`Unnamed: 0,sequence,label`) and plain CSVs (`sequence[,label]`).
4. Replaced duplicate-unsafe `uni_to_index` with verified positional indexing aligned to `dgl_graph.bin`
   (and cross-checked against `manifest.json` when present).
5. Automatically prints evaluation metrics when a ground-truth `label` column is present.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import dgl
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from train import GNNModel, GraphDataset, evaluate_predictions


def infer(model: torch.nn.Module, dataloader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    all_preds = []
    with torch.no_grad():
        for graph, _, _ in dataloader:
            graph = graph.to(device)
            wildtype_seq = graph.ndata["wildtype_seq"]
            preds = model(graph, wildtype_seq).squeeze(1).cpu().numpy()
            all_preds.append(preds)
    return np.concatenate(all_preds)


def collate_fn(batch):
    graphs, seqs, positions = zip(*batch)
    return dgl.batch(graphs), seqs, positions


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run ToxGIN inference on preprocessed peptide graphs.")
    parser.add_argument("--csv", type=str, default="test_sequence.csv", help="Input sequence CSV path.")
    parser.add_argument("--data-dir", type=str, default="test_dataset", help="Directory with dgl_graph.bin and <seq>.npz.")
    parser.add_argument("--model", type=str, default="model/best_model.pth", help="Path to trained checkpoint.")
    parser.add_argument("--out", type=str, default="predictions.csv", help="Output predictions CSV path.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--in-dim", type=int, default=None, help="Input node feature dim (inferred automatically if omitted).")
    parser.add_argument("--hidden-dim", type=int, default=1024)
    return parser


def run_inference() -> None:
    args = build_arg_parser().parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}. "
            f"Download the pretrained checkpoint from the link in `model/README.md` or train one with `train.py`."
        )

    test_dataset = GraphDataset(args.csv, args.data_dir, require_labels=False)
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=collate_fn,
    )

    sample_graph, _, _ = test_dataset[0]
    in_dim = args.in_dim or int(sample_graph.ndata["wildtype_seq"].shape[-1])
    model = GNNModel(in_dim=in_dim, hidden_dim=args.hidden_dim).to(device)
    model.load_state_dict(torch.load(str(model_path), map_location=device))

    predictions = infer(model, test_dataloader, device)

    df_out = pd.read_csv(args.csv)
    if df_out.columns[0].startswith("Unnamed") or df_out.columns[0] == "":
        df_out = pd.read_csv(args.csv, index_col=0)
    df_out["predicted_probability"] = predictions
    df_out.to_csv(args.out)
    print(f"Predictions saved to '{args.out}' ({len(predictions)} peptides)")

    if "label" in df_out.columns:
        metrics = evaluate_predictions(df_out["label"].astype(np.int32).values, predictions)
        print(
            f"Evaluation on {args.csv}: "
            f"AUROC={metrics['AUROC']:.4f}, AUPRC={metrics['AUPRC']:.4f}, "
            f"ACC={metrics['ACC']:.4f}, F1={metrics['F1']:.4f}, MCC={metrics['MCC']:.4f}, "
            f"SE={metrics['SN']:.4f}, SP={metrics['SP']:.4f}"
        )


if __name__ == "__main__":
    run_inference()
