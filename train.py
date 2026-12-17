#!/usr/bin/env python3
"""Training script for ToxGIN (5-fold cross-validation + optional independent test evaluation).

Key fixes over the initial release:
1. Removed hardcoded non-existent paths (`peptide.csv`, `train_dataset_5`); added CLI arguments
   defaulting to `--csv train_sequence.csv --data-dir train_dataset` (and supporting `data_cleaned/*.csv`).
2. Fixed double-weighted loss aggregation (`BCELoss(reduction='sum')` previously multiplied by `batch_size` again)
   and fixed per-batch validation TensorBoard logging.
3. Fixed `UnboundLocalError` on `min_not_update_count` (initialized to 0; `best_mcc = -1.0`) and `ZeroDivisionError`
   in Sensitivity / Specificity / FDR calculation.
4. Fixed batched `dgl.remove_nodes` bug (`if random.random() < 1:` corrupted DGL batch metadata); node dropout is now
   applied safely per individual graph via `dgl.unbatch` / `dgl.batch` while preserving >= 1 node per graph.
5. Replaced duplicate-unsafe `uni_to_index` lookup with verified positional indexing aligned to `dgl_graph.bin`
   (and cross-checked against `manifest.json` when present).
6. Added `--split-mode cluster` (default) to group homologous sequences (>= 80% global NW identity) into the same
   CV fold, preventing cross-fold homology leakage (use `--split-mode stratified` for legacy random CV).
7. Removed leftover `some_function()` debug stub and added fold mean +/- SD summary plus optional test evaluation.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import dgl
import dgl.nn
import dgl.nn.pytorch
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm


def load_sequence_df(csv_path: str | Path) -> pd.DataFrame:
    """Load CSV with or without an unnamed leading index column."""
    df = pd.read_csv(csv_path)
    if "sequence" not in df.columns:
        raise ValueError(f"'sequence' column missing in {csv_path}. Columns: {list(df.columns)}")
    if df.columns[0].startswith("Unnamed") or df.columns[0] == "":
        df = df.drop(columns=[df.columns[0]])
    df = df.reset_index(drop=True)
    df["sequence"] = df["sequence"].astype(str).str.strip().str.upper()
    return df


class GraphDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        csv_path: str | Path,
        dir_path: str | Path,
        positions: Optional[np.ndarray | List[int]] = None,
        add_self_loop: bool = False,
        require_labels: bool = True,
    ):
        super().__init__()
        self.dir_path = Path(dir_path)
        graph_bin = self.dir_path / "dgl_graph.bin"
        if not graph_bin.exists():
            raise FileNotFoundError(
                f"Preprocessed graph file not found: {graph_bin}. "
                f"Download the preprocessed dataset or run `preprocess.py` first."
            )
        self.graphs, _ = dgl.load_graphs(str(graph_bin))
        self.df = load_sequence_df(csv_path)
        if require_labels and "label" not in self.df.columns:
            raise ValueError(f"'label' column required for training in {csv_path}.")
        if len(self.graphs) != len(self.df):
            raise ValueError(
                f"Graph count ({len(self.graphs)}) does not match CSV row count ({len(self.df)}) "
                f"for {csv_path} and {graph_bin}. If you switched to a cleaned CSV under `data_cleaned/`, "
                f"re-run `preprocess.py` for that CSV so `dgl_graph.bin` stays aligned."
            )

        manifest_path = self.dir_path / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            m_seqs = [rec["sequence"] for rec in manifest.get("records", [])]
            if m_seqs and m_seqs != self.df["sequence"].tolist():
                raise ValueError(
                    f"Sequence order in {csv_path} does not match {manifest_path}. "
                    f"Re-run `preprocess.py` to regenerate aligned graphs."
                )

        self.add_self_loop = add_self_loop
        self.require_labels = require_labels
        self.positions = np.arange(len(self.df)) if positions is None else np.asarray(positions, dtype=np.int64)

    def __getitem__(self, i: int):
        pos = int(self.positions[i])
        row = self.df.iloc[pos]
        seq = row["sequence"]
        graph = self.graphs[pos].clone()
        if self.add_self_loop:
            graph = dgl.add_self_loop(graph)

        feat_path = self.dir_path / f"{seq}.npz"
        if not feat_path.exists():
            raise FileNotFoundError(f"Missing node feature file: {feat_path}")
        with np.load(feat_path) as wildtype_feature:
            wildtype_seq = wildtype_feature["wildtype_seq"].astype(np.float32)

        if wildtype_seq.shape[0] != graph.num_nodes():
            raise RuntimeError(
                f"Node/feature length mismatch at row {pos} ({seq}): "
                f"graph has {graph.num_nodes()} nodes vs feature shape {wildtype_seq.shape}."
            )
        graph.ndata["wildtype_seq"] = torch.from_numpy(wildtype_seq)
        if self.require_labels:
            label = int(row["label"])
            return graph, label, pos
        return graph, seq, pos

    def __len__(self) -> int:
        return len(self.positions)


class GIN(torch.nn.Module):
    def __init__(self, in_dim: int, layer_num: int = 4):
        super().__init__()
        self.convs = torch.nn.ModuleList()
        self.activations = torch.nn.ModuleList()
        self.batch_norms = torch.nn.ModuleList()
        for _ in range(layer_num):
            self.convs.append(
                dgl.nn.pytorch.GINConv(
                    torch.nn.Sequential(
                        torch.nn.Linear(in_dim, in_dim, bias=False),
                        torch.nn.BatchNorm1d(in_dim),
                        torch.nn.LeakyReLU(),
                        torch.nn.Linear(in_dim, in_dim, bias=False),
                    ),
                    learn_eps=False,
                )
            )
            self.activations.append(torch.nn.LeakyReLU())
            self.batch_norms.append(torch.nn.BatchNorm1d(in_dim))
        self.layer_num = layer_num
        self.out_dim = in_dim * (layer_num + 1)

    def forward(self, g, h):
        hs = [h]
        for conv, batch_norm, act in zip(self.convs, self.batch_norms, self.activations):
            h = conv(g, h)
            h = batch_norm(h)
            h = act(h)
            hs.append(h)
        return torch.cat(hs, dim=-1)


class GNNModel(torch.nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dropout_rate: float = 0.5):
        super().__init__()
        self.comp = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden_dim),
            torch.nn.LeakyReLU(),
        )
        self.gcn = GIN(hidden_dim)
        self.classifier = torch.nn.Sequential(
            torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(self.gcn.out_dim, self.gcn.out_dim),
            torch.nn.LeakyReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(self.gcn.out_dim, 3000),
            torch.nn.LeakyReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(3000, 2000),
            torch.nn.LeakyReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(2000, 1000),
            torch.nn.LeakyReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(1000, 1),
            torch.nn.Sigmoid(),
        )

    def forward(self, g, wildtype_seq):
        wildtype_h = self.comp(wildtype_seq)
        gcn_h = self.gcn(g, wildtype_h)
        with g.local_scope():
            g.ndata["h"] = gcn_h
            hg = dgl.readout_nodes(g, "h", op="sum")
        return self.classifier(hg)


def safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den > 0 else 0.0


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_bin = (y_pred > threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y_true, y_bin, labels=[0, 1]).ravel()
    has_both = len(np.unique(y_true)) == 2
    return {
        "AUROC": float(roc_auc_score(y_true, y_pred)) if has_both else 0.0,
        "AUPRC": float(average_precision_score(y_true, y_pred)) if has_both else 0.0,
        "ACC": float(accuracy_score(y_true, y_bin)),
        "F1": float(f1_score(y_true, y_bin, zero_division=0)),
        "MCC": float(matthews_corrcoef(y_true, y_bin)) if len(np.unique(y_bin)) > 1 and has_both else 0.0,
        "SN": safe_div(tp, tp + fn),
        "SP": safe_div(tn, tn + fp),
        "FDR": safe_div(fp, tp + fp),
    }


def drop_nodes_per_graph(batched_graph: dgl.DGLGraph, drop_prob: float, max_frac: float = 0.1) -> dgl.DGLGraph:
    """Safely apply random node dropout per individual peptide graph without breaking DGL batching."""
    if drop_prob <= 0.0:
        return batched_graph
    subgraphs = dgl.unbatch(batched_graph)
    out_graphs = []
    for g in subgraphs:
        n = g.num_nodes()
        if n > 2 and random.random() < drop_prob:
            max_drop = max(1, int(n * max_frac))
            max_drop = min(max_drop, n - 1)
            n_drop = random.randint(1, max_drop)
            nodes_to_drop = np.random.choice(n, n_drop, replace=False)
            g = dgl.remove_nodes(g, torch.from_numpy(nodes_to_drop))
        out_graphs.append(g)
    return dgl.batch(out_graphs)


def _nw_global_identity(s1: str, s2: str) -> float:
    la, lb = len(s1), len(s2)
    prev_s = [-j for j in range(lb + 1)]
    prev_m = [0] * (lb + 1)
    for i in range(1, la + 1):
        c1 = s1[i - 1]
        curr_s = [-i] + [0] * lb
        curr_m = [0] * (lb + 1)
        for j in range(1, lb + 1):
            is_match = 1 if c1 == s2[j - 1] else 0
            best_s = prev_s[j - 1] + (2 if is_match else -1)
            best_m = prev_m[j - 1] + is_match
            s_up = prev_s[j] - 1
            if s_up > best_s or (s_up == best_s and prev_m[j] > best_m):
                best_s, best_m = s_up, prev_m[j]
            s_left = curr_s[j - 1] - 1
            if s_left > best_s or (s_left == best_s and curr_m[j - 1] > best_m):
                best_s, best_m = s_left, curr_m[j - 1]
            curr_s[j] = best_s
            curr_m[j] = best_m
        prev_s, prev_m = curr_s, curr_m
    return prev_m[lb] / max(la, lb)


def build_homology_cluster_folds(
    seqs: List[str],
    labels: np.ndarray,
    n_splits: int = 5,
    threshold: float = 0.80,
    seed: int = 3407,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Greedy length-ordered sequence clustering followed by stratified group fold assignment.

    Ensures sequences sharing >= `threshold` global NW identity (with k-mer prefiltering for speed)
    are assigned to the same cross-validation fold.
    """
    order = sorted(range(len(seqs)), key=lambda i: (-len(seqs[i]), i))
    k = 3
    kmer_to_reps: Dict[str, List[int]] = {}
    reps: List[int] = []
    clusters: List[List[int]] = []

    for idx in order:
        s = seqs[idx]
        ls = len(s)
        cand_reps = set()
        for pos in range(max(1, ls - k + 1)):
            km = s[pos:pos + k]
            if km in kmer_to_reps:
                cand_reps.update(kmer_to_reps[km])
        assigned_cid = -1
        for cid in cand_reps:
            r_seq = seqs[reps[cid]]
            lr = len(r_seq)
            if min(ls, lr) / max(ls, lr) < threshold:
                continue
            if _nw_global_identity(s, r_seq) >= threshold - 1e-9:
                assigned_cid = cid
                break
        if assigned_cid >= 0:
            clusters[assigned_cid].append(idx)
        else:
            cid = len(reps)
            reps.append(idx)
            clusters.append([idx])
            for pos in range(max(1, ls - k + 1)):
                kmer_to_reps.setdefault(s[pos:pos + k], []).append(cid)

    # Greedy balanced fold assignment preserving class balance per fold
    rng = random.Random(seed)
    cluster_ids = list(range(len(clusters)))
    rng.shuffle(cluster_ids)
    cluster_ids.sort(key=lambda c: -len(clusters[c]))

    fold_pos = [0] * n_splits
    fold_neg = [0] * n_splits
    fold_members: List[List[int]] = [[] for _ in range(n_splits)]

    for cid in cluster_ids:
        members = clusters[cid]
        c_pos = int(sum(labels[m] == 1 for m in members))
        c_neg = len(members) - c_pos
        best_f = min(
            range(n_splits),
            key=lambda f: (fold_pos[f] + fold_neg[f], abs((fold_pos[f] + c_pos) - (fold_neg[f] + c_neg))),
        )
        fold_members[best_f].extend(members)
        fold_pos[best_f] += c_pos
        fold_neg[best_f] += c_neg

    all_idx = set(range(len(seqs)))
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for f in range(n_splits):
        val_idx = np.array(sorted(fold_members[f]), dtype=np.int64)
        tr_idx = np.array(sorted(all_idx - set(fold_members[f])), dtype=np.int64)
        splits.append((tr_idx, val_idx))
    print(f"Clustered {len(seqs)} sequences into {len(clusters)} clusters at {threshold:.0%} identity for {n_splits}-fold CV.")
    return splits


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    dgl.seed(seed)


def one_fold(
    csv_path: str | Path,
    data_dir: str | Path,
    train_positions: np.ndarray,
    val_positions: np.ndarray,
    log_csv: str | Path,
    model_output_dir: str | Path,
    device: torch.device,
    cv_num: int,
    args: argparse.Namespace,
) -> Dict[str, float]:
    writer_log = SummaryWriter(f"{model_output_dir}/CV_{cv_num}")
    print(f"CV{cv_num}==================================")
    set_seed(args.seed + cv_num)

    criterion = torch.nn.BCELoss(reduction="mean")
    train_dataset = GraphDataset(csv_path, data_dir, train_positions)
    train_dataloader = dgl.dataloading.GraphDataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=len(train_dataset) > args.batch_size,
        num_workers=0,
    )
    val_dataset = GraphDataset(csv_path, data_dir, val_positions)
    val_dataloader = dgl.dataloading.GraphDataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )

    sample_graph, _, _ = next(iter(train_dataloader))
    feature_dim = sample_graph.ndata["wildtype_seq"].shape[-1]
    print(f"Node feature_dim = {feature_dim}")
    model = GNNModel(feature_dim, args.hidden_dim, dropout_rate=args.dropout).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)
    st = time.time()

    best_mcc = -1.0
    best_metrics: Dict[str, float] = {}
    min_not_update_count = 0
    ckpt_path = Path(model_output_dir) / f"best_model{cv_num}.pth"

    for epoch in range(args.epochs):
        model.train()
        total_train_loss = 0.0
        count = 0
        for graph, label, _ in tqdm(train_dataloader, leave=False, desc=f"CV{cv_num} E{epoch+1}"):
            graph = drop_nodes_per_graph(graph, drop_prob=args.node_drop_prob)
            graph = graph.to(device)
            label = label.float().to(device)
            wildtype_seq = graph.ndata["wildtype_seq"]
            pred_labels = model(graph, wildtype_seq).squeeze(1)

            loss = criterion(pred_labels, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            bs = label.size(0)
            count += bs
            total_train_loss += loss.item() * bs

        avg_train_loss = total_train_loss / max(count, 1)
        scheduler.step()

        model.eval()
        total_val_loss = 0.0
        val_count = 0
        y_pred, y_true = [], []
        with torch.no_grad():
            for graph, labels, _ in val_dataloader:
                graph = graph.to(device)
                labels = labels.float().to(device)
                wildtype_seq = graph.ndata["wildtype_seq"]
                pred_labels = model(graph, wildtype_seq).squeeze(1)
                loss = criterion(pred_labels, labels)
                bs = labels.size(0)
                val_count += bs
                total_val_loss += loss.item() * bs
                y_pred.extend(pred_labels.cpu().numpy().tolist())
                y_true.extend(labels.cpu().numpy().tolist())

        avg_val_loss = total_val_loss / max(val_count, 1)
        metrics = evaluate_predictions(np.array(y_true), np.array(y_pred))
        spent_time = time.time() - st

        writer_log.add_scalar("Loss/train", avg_train_loss, epoch)
        writer_log.add_scalar("Loss/val", avg_val_loss, epoch)
        writer_log.add_scalar("Accuracy/val", metrics["ACC"], epoch)
        writer_log.add_scalar("F1_Score/val", metrics["F1"], epoch)
        writer_log.add_scalar("MCC/val", metrics["MCC"], epoch)
        writer_log.add_scalar("AUROC/val", metrics["AUROC"], epoch)
        writer_log.add_scalar("AUPRC/val", metrics["AUPRC"], epoch)
        writer_log.add_scalar("Sensitivity/val", metrics["SN"], epoch)
        writer_log.add_scalar("Specificity/val", metrics["SP"], epoch)
        writer_log.add_scalar("FDR/val", metrics["FDR"], epoch)

        print(
            f"CV{cv_num} Epoch [{epoch+1}/{args.epochs}] ({spent_time/60:.2f}m) | "
            f"TrainLoss={avg_train_loss:.4f} ValLoss={avg_val_loss:.4f} | "
            f"AUROC={metrics['AUROC']:.4f} AUPRC={metrics['AUPRC']:.4f} "
            f"ACC={metrics['ACC']:.4f} F1={metrics['F1']:.4f} MCC={metrics['MCC']:.4f} "
            f"SN={metrics['SN']:.4f} SP={metrics['SP']:.4f}"
        )

        with open(log_csv, "a", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow([
                cv_num, epoch, metrics["AUROC"], metrics["AUPRC"], metrics["ACC"],
                metrics["F1"], metrics["MCC"], avg_train_loss, avg_val_loss,
                metrics["SN"], metrics["SP"], metrics["FDR"],
            ])

        if metrics["MCC"] > best_mcc:
            best_mcc = metrics["MCC"]
            best_metrics = dict(metrics)
            min_not_update_count = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            min_not_update_count += 1

        if min_not_update_count > args.patience:
            print(f"Early stopping at epoch {epoch+1} (best val MCC={best_mcc:.4f})")
            break
        if spent_time > args.max_fold_seconds:
            print(f"Fold time limit ({args.max_fold_seconds}s) reached.")
            break

    writer_log.close()
    print(f"CV{cv_num} finished! best_val_MCC={best_mcc:.4f}")
    return best_metrics


def evaluate_test_ensemble(
    test_csv: str | Path,
    test_dir: str | Path,
    model_output_dir: str | Path,
    n_splits: int,
    hidden_dim: int,
    dropout: float,
    batch_size: int,
    device: torch.device,
) -> None:
    test_ds = GraphDataset(test_csv, test_dir, require_labels=True)
    test_loader = dgl.dataloading.GraphDataLoader(test_ds, batch_size=batch_size, shuffle=False, drop_last=False)
    sample_graph, _, _ = test_ds[0]
    feature_dim = sample_graph.ndata["wildtype_seq"].shape[-1]

    y_true = test_ds.df["label"].astype(np.int32).values
    fold_probs = []
    fold_metrics = []
    for cv_num in range(n_splits):
        ckpt = Path(model_output_dir) / f"best_model{cv_num}.pth"
        model = GNNModel(feature_dim, hidden_dim, dropout_rate=dropout).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.eval()
        preds = []
        with torch.no_grad():
            for graph, _, _ in test_loader:
                graph = graph.to(device)
                p = model(graph, graph.ndata["wildtype_seq"]).squeeze(1).cpu().numpy()
                preds.append(p)
        probs = np.concatenate(preds)
        fold_probs.append(probs)
        fold_metrics.append(evaluate_predictions(y_true, probs))

    ens_probs = np.mean(fold_probs, axis=0)
    ens_metrics = evaluate_predictions(y_true, ens_probs)
    print("\n=== Independent Test Evaluation (5-Fold Mean +/- SD & Ensemble) ===")
    for key in ["AUROC", "AUPRC", "ACC", "F1", "MCC", "SN", "SP"]:
        vals = [m[key] for m in fold_metrics]
        print(f"  {key:6s}: mean={np.mean(vals):.4f} +/- {np.std(vals):.4f} | ensemble={ens_metrics[key]:.4f}")

    out_df = test_ds.df.copy()
    out_df["predicted_probability"] = ens_probs
    out_df.to_csv(Path(model_output_dir) / "test_ensemble_predictions.csv")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train ToxGIN with 5-fold cross-validation.")
    parser.add_argument("--csv", type=str, default="train_sequence.csv", help="Training sequence CSV path.")
    parser.add_argument("--data-dir", type=str, default="train_dataset", help="Directory containing dgl_graph.bin and .npz files.")
    parser.add_argument("--output-dir", type=str, default="output_model")
    parser.add_argument("--test-csv", type=str, default=None, help="Optional held-out test CSV for post-CV evaluation.")
    parser.add_argument("--test-dir", type=str, default=None, help="Optional preprocessed test dataset directory.")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument(
        "--split-mode",
        choices=["cluster", "stratified"],
        default="cluster",
        help="'cluster' (default) prevents >=cluster-threshold homology leakage across CV folds; 'stratified' reproduces legacy random CV.",
    )
    parser.add_argument("--cluster-threshold", type=float, default=0.80)
    parser.add_argument("--hidden-dim", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--node-drop-prob", type=float, default=0.0, help="Per-graph random node drop probability (0.0 disables).")
    parser.add_argument("--max-fold-seconds", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=3407)
    return parser


def run() -> None:
    args = build_arg_parser().parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    df = load_sequence_df(args.csv)
    labels = df["label"].astype(np.int32).values

    if args.split_mode == "cluster":
        splits = build_homology_cluster_folds(
            df["sequence"].tolist(),
            labels,
            n_splits=args.n_splits,
            threshold=args.cluster_threshold,
            seed=args.seed,
        )
    else:
        skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
        splits = [(tr, va) for tr, va in skf.split(df, labels)]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    initial_time = time.strftime("%Y%m%d-%H%M%S")
    log_csv = out_dir / f"training_log_{initial_time}.csv"

    with open(log_csv, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow(
            ["CV", "Epoch", "AUROC", "AUPRC", "Accuracy", "F1", "MCC", "Train Loss", "Val Loss", "SN", "SP", "FDR"]
        )

    fold_summaries = []
    for cv_num, (train_pos, val_pos) in enumerate(splits):
        best_m = one_fold(args.csv, args.data_dir, train_pos, val_pos, log_csv, out_dir, device, cv_num, args)
        fold_summaries.append(best_m)
        gc.collect()

    print("\n=== Cross-Validation Best-Epoch Summary (Mean +/- SD) ===")
    for key in ["AUROC", "AUPRC", "ACC", "F1", "MCC", "SN", "SP"]:
        vals = [m[key] for m in fold_summaries if key in m]
        if vals:
            print(f"  {key:6s}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}")

    final_time = time.strftime("%Y%m%d-%H%M%S")
    final_log = out_dir / f"final_training_log_{final_time}.csv"
    os.replace(log_csv, final_log)
    print(f"Training complete. Results saved to {final_log}")

    if args.test_csv and args.test_dir:
        evaluate_test_ensemble(
            args.test_csv, args.test_dir, out_dir, args.n_splits,
            args.hidden_dim, args.dropout, args.batch_size, device,
        )


if __name__ == "__main__":
    run()
