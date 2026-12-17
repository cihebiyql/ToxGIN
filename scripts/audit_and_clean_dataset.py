#!/usr/bin/env python3
"""Reproducible dataset audit and cleaning pipeline for ToxGIN.

Audits the original published CSV files (`train_sequence.csv`, `test_sequence.csv`,
`predictions.csv`) without modifying them in place (preserving positional alignment
with the Google Drive `dgl_graph.bin` files), and generates audited cleaned splits
under `data_cleaned/` plus provenance manifests under `audit_reports/`.

Usage:
    python scripts/audit_and_clean_dataset.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

try:
    from numba import njit, prange
    HAS_NUMBA = True
except Exception:
    HAS_NUMBA = False

AA_LIST = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_INT = {aa: idx for idx, aa in enumerate(AA_LIST)}

# Primary-source Swiss-Prot (UniProtKB reviewed) verifications for the 9 exact
# train/test label-reversed sequences and 1 near-identical snake-venom PLA2
# mislabeled as non-toxic in test_sequence.csv.
VERIFIED_UNIPROT_CURATION: Dict[str, Dict[str, str]] = {
    "FIGTALGIASAIPAIVKLFK": {
        "accession": "P82428",
        "protein": "M-poneritoxin-Ng1f (Neoponera goeldii)",
        "uniprot_kw": "KW-0800:Toxin; KW-0354:Hemolysis",
        "true_label": "1",
        "issue": "mislabeled_0_in_train_inherited_from_ATSE_ToxIBTL",
    },
    "GCRQCGGGCNKHGKCINGKCKCY": {
        "accession": "P0C8X6/P0C8L2",
        "protein": "Potassium channel toxin alpha-KTx 13.4 (Tityus stigmurus)",
        "uniprot_kw": "KW-0800:Toxin",
        "true_label": "1",
        "issue": "mislabeled_0_in_train_inherited_from_ATSE_ToxIBTL",
    },
    "GFMDLIKKAGGWLKKKGPALIKAALQE": {
        "accession": "P0DSI9",
        "protein": "U1-poneritoxin-Na3b (Neoponera apicalis)",
        "uniprot_kw": "KW-0800:Toxin",
        "true_label": "1",
        "issue": "mislabeled_0_in_train_inherited_from_ATSE_ToxIBTL",
    },
    "GIWGTALKWGVKLLPKLVGMAQTKKQ": {
        "accession": "P82426",
        "protein": "M-poneritoxin-Ng1d (Neoponera goeldii)",
        "uniprot_kw": "KW-0800:Toxin; KW-0354:Hemolysis",
        "true_label": "1",
        "issue": "mislabeled_0_in_train_inherited_from_ATSE_ToxIBTL",
    },
    "GWKDWAKKAGGWLKKKGPGMAKAALKAAMQ": {
        "accession": "P82414",
        "protein": "M-poneritoxin-Ng3a (Neoponera goeldii)",
        "uniprot_kw": "KW-0800:Toxin",
        "true_label": "1",
        "issue": "mislabeled_0_in_train_inherited_from_ATSE_ToxIBTL",
    },
    "GWKDWLNKGKEWLKKKGPGIMKAALKAATQ": {
        "accession": "P82416",
        "protein": "M-poneritoxin-Ng3c (Neoponera goeldii)",
        "uniprot_kw": "KW-0800:Toxin",
        "true_label": "1",
        "issue": "mislabeled_0_in_train_inherited_from_ATSE_ToxIBTL",
    },
    "GWRDWLKKGKEWIKAKGPGIVKAALKAAVQ": {
        "accession": "P0DSJ0",
        "protein": "U1-poneritoxin-Ni3b (Neoponera inversa)",
        "uniprot_kw": "KW-0800:Toxin",
        "true_label": "1",
        "issue": "mislabeled_0_in_train_inherited_from_ATSE_ToxIBTL",
    },
    "MSAEALADPKADPLAGPNPDADPEAINLKAIAALAKKLLG": {
        "accession": "A0SPI0",
        "protein": "Mastoparan-like peptide 12c (Vespa magnifica)",
        "uniprot_kw": "KW-0800:Toxin",
        "true_label": "1",
        "issue": "mislabeled_0_in_train_inherited_from_ATSE_ToxIBTL",
    },
    "SIKEKICKIIEAKIGKKPPFCP": {
        "accession": "P0C1R2",
        "protein": "Sylverin (Protonectarina sylveirae)",
        "uniprot_kw": "KW-0800:Toxin",
        "true_label": "1",
        "issue": "mislabeled_0_in_train_inherited_from_ATSE_ToxIBTL",
    },
    "NLMQFELLIMKVAGRSGIVWYSDY": {
        "accession": "P82895",
        "protein": "Acidic phospholipase A2 4 (Trimeresurus stejnegeri venom)",
        "uniprot_kw": "Missing KW-0800 tag in UniProt; 95.8% identical to train toxin P0DJP9",
        "true_label": "1",
        "issue": "snake_venom_PLA2_mislabeled_0_in_test",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def encode_sequences(seqs: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    max_len = max(len(s) for s in seqs)
    arr = np.full((len(seqs), max_len), -1, dtype=np.int8)
    lens = np.zeros(len(seqs), dtype=np.int32)
    for i, s in enumerate(seqs):
        lens[i] = len(s)
        for j, ch in enumerate(s):
            arr[i, j] = AA_TO_INT[ch]
    return arr, lens


def _nw_matches_py(a: np.ndarray, la: int, b: np.ndarray, lb: int) -> int:
    prev_s = [-j for j in range(lb + 1)]
    prev_m = [0] * (lb + 1)
    for i in range(1, la + 1):
        ai = int(a[i - 1])
        curr_s = [-i] + [0] * lb
        curr_m = [0] * (lb + 1)
        for j in range(1, lb + 1):
            is_match = 1 if ai == int(b[j - 1]) else 0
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
    return prev_m[lb]


if HAS_NUMBA:
    @njit(inline="always")
    def _nw_matches_nb(a, la, b, lb):
        prev_s = np.empty(lb + 1, dtype=np.int32)
        curr_s = np.empty(lb + 1, dtype=np.int32)
        prev_m = np.empty(lb + 1, dtype=np.int32)
        curr_m = np.empty(lb + 1, dtype=np.int32)
        for j in range(lb + 1):
            prev_s[j] = -j
            prev_m[j] = 0
        for i in range(1, la + 1):
            ai = a[i - 1]
            curr_s[0] = -i
            curr_m[0] = 0
            for j in range(1, lb + 1):
                is_match = 1 if ai == b[j - 1] else 0
                best_s = prev_s[j - 1] + (2 if is_match else -1)
                best_m = prev_m[j - 1] + is_match
                s_up = prev_s[j] - 1
                if s_up > best_s or (s_up == best_s and prev_m[j] > best_m):
                    best_s = s_up
                    best_m = prev_m[j]
                s_left = curr_s[j - 1] - 1
                if s_left > best_s or (s_left == best_s and curr_m[j - 1] > best_m):
                    best_s = s_left
                    best_m = curr_m[j - 1]
                curr_s[j] = best_s
                curr_m[j] = best_m
            for j in range(lb + 1):
                prev_s[j] = curr_s[j]
                prev_m[j] = curr_m[j]
        return prev_m[lb]

    @njit(parallel=True)
    def _cross_best_nb(te_arr, te_lens, te_labels, tr_arr, tr_lens, tr_labels):
        n_te = len(te_lens)
        n_tr = len(tr_lens)
        best_max = np.zeros(n_te, dtype=np.float64)
        best_max_j = np.full(n_te, -1, dtype=np.int32)
        best_min = np.zeros(n_te, dtype=np.float64)
        best_opp = np.zeros(n_te, dtype=np.float64)
        best_opp_j = np.full(n_te, -1, dtype=np.int32)
        for i in prange(n_te):
            la = te_lens[i]
            a = te_arr[i]
            tl = te_labels[i]
            bm = -1.0; bmj = -1
            bmin = -1.0
            bo = -1.0; boj = -1
            for j in range(n_tr):
                lb = tr_lens[j]
                m = _nw_matches_nb(a, la, tr_arr[j], lb)
                dmax = la if la >= lb else lb
                dmin = la if la <= lb else lb
                imax = m / dmax
                imin = m / dmin
                if imax > bm:
                    bm = imax; bmj = j
                if imin > bmin:
                    bmin = imin
                if tr_labels[j] != tl and imax > bo:
                    bo = imax; boj = j
            best_max[i] = bm; best_max_j[i] = bmj
            best_min[i] = bmin
            best_opp[i] = bo; best_opp_j[i] = boj
        return best_max, best_max_j, best_min, best_opp, best_opp_j

    @njit(parallel=True)
    def _within_matrix_ge_nb(arr, lens, thr):
        n = len(lens)
        best = np.zeros(n, dtype=np.float64)
        best_j = np.full(n, -1, dtype=np.int32)
        for i in prange(n):
            la = lens[i]
            a = arr[i]
            bm = -1.0; bmj = -1
            for j in range(n):
                if i == j:
                    continue
                lb = lens[j]
                if min(la, lb) / max(la, lb) < thr:
                    continue
                m = _nw_matches_nb(a, la, arr[j], lb)
                imax = m / (la if la >= lb else lb)
                if imax > bm:
                    bm = imax; bmj = j
            best[i] = bm; best_j[i] = bmj
        return best, best_j


def cross_best_identity(te_arr, te_lens, te_labels, tr_arr, tr_lens, tr_labels):
    if HAS_NUMBA:
        return _cross_best_nb(te_arr, te_lens, te_labels, tr_arr, tr_lens, tr_labels)
    n_te, n_tr = len(te_lens), len(tr_lens)
    best_max = np.zeros(n_te, dtype=np.float64)
    best_max_j = np.full(n_te, -1, dtype=np.int32)
    best_min = np.zeros(n_te, dtype=np.float64)
    best_opp = np.zeros(n_te, dtype=np.float64)
    best_opp_j = np.full(n_te, -1, dtype=np.int32)
    for i in range(n_te):
        la, a, tl = int(te_lens[i]), te_arr[i], int(te_labels[i])
        bm = -1.0; bmj = -1; bmin = -1.0; bo = -1.0; boj = -1
        for j in range(n_tr):
            lb = int(tr_lens[j])
            m = _nw_matches_py(a, la, tr_arr[j], lb)
            imax = m / max(la, lb)
            imin = m / min(la, lb)
            if imax > bm:
                bm, bmj = imax, j
            if imin > bmin:
                bmin = imin
            if int(tr_labels[j]) != tl and imax > bo:
                bo, boj = imax, j
        best_max[i], best_max_j[i] = bm, bmj
        best_min[i] = bmin
        best_opp[i], best_opp_j[i] = bo, boj
    return best_max, best_max_j, best_min, best_opp, best_opp_j


def greedy_dedup_within(seqs: List[str], threshold: float = 0.90) -> Tuple[List[int], List[Tuple[int, int, float]]]:
    """Greedy length-sorted deduplication removing sequences with >= threshold NW global identity."""
    order = sorted(range(len(seqs)), key=lambda i: (-len(seqs[i]), i))
    arr, lens = encode_sequences(seqs)
    kept: List[int] = []
    removed: List[Tuple[int, int, float]] = []
    for idx in order:
        la = int(lens[idx])
        is_dup = False
        for k_idx in kept:
            lb = int(lens[k_idx])
            if min(la, lb) / max(la, lb) < threshold:
                continue
            m = _nw_matches_nb(arr[idx], la, arr[k_idx], lb) if HAS_NUMBA else _nw_matches_py(arr[idx], la, arr[k_idx], lb)
            ident = m / max(la, lb)
            if ident >= threshold - 1e-9:
                removed.append((idx, k_idx, float(ident)))
                is_dup = True
                break
        if not is_dup:
            kept.append(idx)
    kept.sort()
    return kept, removed


def calc_metrics(y_true: np.ndarray, y_prob: np.ndarray, thr: float = 0.5) -> Dict[str, float | int | None]:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    if n == 0:
        return {"n": 0}
    y_hat = (y_prob > thr).astype(int)
    tp = int(((y_true == 1) & (y_hat == 1)).sum())
    tn = int(((y_true == 0) & (y_hat == 0)).sum())
    fp = int(((y_true == 0) & (y_hat == 1)).sum())
    fn = int(((y_true == 1) & (y_hat == 0)).sum())
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    acc = (tp + tn) / n
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom else 0.0
    auroc = auprc = None
    if n_pos > 0 and n_neg > 0:
        order = np.argsort(y_prob)
        sp = y_prob[order]
        ranks = np.empty(n, dtype=float)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and sp[j + 1] == sp[i]:
                j += 1
            ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        auroc = float((ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
        desc = np.argsort(-y_prob)
        sp2, sy2 = y_prob[desc], y_true[desc]
        distinct = np.where(np.diff(sp2))[0]
        tidx = np.r_[distinct, n - 1]
        tps = np.cumsum(sy2)[tidx]
        fps = (1 + tidx) - tps
        prec = tps / (tps + fps)
        rec = tps / n_pos
        auprc = float(np.sum((rec - np.r_[0.0, rec[:-1]]) * prec))
    return {
        "n": int(n), "pos": n_pos, "neg": n_neg,
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "AUROC": round(auroc, 4) if auroc is not None else None,
        "AUPRC": round(auprc, 4) if auprc is not None else None,
        "ACC": round(acc, 4), "F1": round(f1, 4), "MCC": round(mcc, 4),
        "SE": round(tp / n_pos, 4) if n_pos else None,
        "SP": round(tn / n_neg, 4) if n_neg else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit ToxGIN datasets and build cleaned splits.")
    parser.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--out-data-dir", type=Path, default=None)
    parser.add_argument("--out-report-dir", type=Path, default=None)
    args = parser.parse_args()

    repo = args.repo_dir
    out_data = args.out_data_dir or (repo / "data_cleaned")
    out_report = args.out_report_dir or (repo / "audit_reports")
    out_data.mkdir(parents=True, exist_ok=True)
    out_report.mkdir(parents=True, exist_ok=True)

    df_tr = pd.read_csv(repo / "train_sequence.csv", index_col=0)
    df_te = pd.read_csv(repo / "test_sequence.csv", index_col=0)
    df_pred = pd.read_csv(repo / "predictions.csv", index_col=0)

    tr_seqs = df_tr["sequence"].astype(str).str.strip().str.upper().tolist()
    tr_labels = df_tr["label"].astype(np.int32).values
    te_seqs = df_te["sequence"].astype(str).str.strip().str.upper().tolist()
    te_labels = df_te["label"].astype(np.int32).values
    te_probs = df_pred["predicted_probability"].astype(np.float64).values

    tr_arr, tr_lens = encode_sequences(tr_seqs)
    te_arr, te_lens = encode_sequences(te_seqs)

    # 1. Cross-split exact & NW global identity against original train_sequence.csv
    id_max, idx_max, id_min, opp_max, opp_idx = cross_best_identity(
        te_arr, te_lens, te_labels, tr_arr, tr_lens, tr_labels
    )

    # Identify exact train-test overlaps
    tr_seq_to_pos = {s: i for i, s in enumerate(tr_seqs)}
    exact_overlap_seqs = sorted(set(tr_seqs) & set(te_seqs))

    # Build Tier 1 (conflict-free):
    # - Remove the 9 exact label-reversed sequences (verified Swiss-Prot KW-0800 toxins)
    #   from train_sequence.csv (where they were erroneously labeled 0).
    # - Remove the 1 confirmed pit-viper snake venom PLA2 (P82895, NLMQFELLIMKVAGRSGIVWYSDY)
    #   mislabeled 0 in test_sequence.csv (95.8% identical to train toxin P0DJP9).
    train_drop_exact = set(exact_overlap_seqs)
    test_drop_known_mislabel = {"NLMQFELLIMKVAGRSGIVWYSDY"}

    tr_clean_mask = np.array([s not in train_drop_exact for s in tr_seqs], dtype=bool)
    te_cf_mask = np.array([s not in test_drop_known_mislabel for s in te_seqs], dtype=bool)

    df_tr_cf = df_tr.loc[tr_clean_mask].reset_index(drop=True)
    df_te_cf = df_te.loc[te_cf_mask].reset_index(drop=True)

    # Recompute cross-split identity of conflict-free test against conflict-free train
    tr_cf_seqs = df_tr_cf["sequence"].astype(str).str.strip().str.upper().tolist()
    tr_cf_labels = df_tr_cf["label"].astype(np.int32).values
    te_cf_seqs = df_te_cf["sequence"].astype(str).str.strip().str.upper().tolist()
    te_cf_labels = df_te_cf["label"].astype(np.int32).values
    tr_cf_arr, tr_cf_lens = encode_sequences(tr_cf_seqs)
    te_cf_arr, te_cf_lens = encode_sequences(te_cf_seqs)

    cf_id_max, cf_idx_max, cf_id_min, cf_opp_max, cf_opp_idx = cross_best_identity(
        te_cf_arr, te_cf_lens, te_cf_labels, tr_cf_arr, tr_cf_lens, tr_cf_labels
    )

    # Build Tier 2 (strict <90% global NW identity vs train AND <80% opposite-label conflict AND <90% within test):
    keep_cross_90 = [
        i for i in range(len(te_cf_seqs))
        if (cf_id_max[i] < 0.90 - 1e-9) and (cf_opp_max[i] < 0.80 - 1e-9)
    ]
    sub_seqs = [te_cf_seqs[i] for i in keep_cross_90]
    within_kept_rel, within_removed_rel = greedy_dedup_within(sub_seqs, threshold=0.90)
    keep_strict_idx = [keep_cross_90[r] for r in within_kept_rel]
    df_te_strict90 = df_te_cf.iloc[keep_strict_idx].reset_index(drop=True)

    # Build Tier 3 (low-homology <50% global NW identity vs train for hard OOD evaluation):
    keep_lt50 = [i for i in keep_strict_idx if cf_id_max[i] < 0.50 - 1e-9]
    df_te_lt50 = df_te_cf.iloc[keep_lt50].reset_index(drop=True)

    # Save cleaned CSVs (clean 0-based index, matching train_sequence.csv schema)
    p_tr_cf = out_data / "train_sequence_conflict_free.csv"
    p_te_cf = out_data / "test_sequence_conflict_free.csv"
    p_tr_90 = out_data / "train_sequence_cdhit90_strict.csv"
    p_te_90 = out_data / "test_sequence_cdhit90_strict.csv"
    p_te_50 = out_data / "test_sequence_low_homology_lt50.csv"

    df_tr_cf.to_csv(p_tr_cf)
    df_te_cf.to_csv(p_te_cf)
    df_tr_cf.to_csv(p_tr_90)
    df_te_strict90.to_csv(p_te_90)
    df_te_lt50.to_csv(p_te_50)

    # Build detailed row-level manifest for all flagged test sequences
    within_removed_seqs = {sub_seqs[r_idx]: (sub_seqs[k_idx], ident) for r_idx, k_idx, ident in within_removed_rel}
    audit_rows = []
    for i, seq in enumerate(te_seqs):
        flags = []
        j_best = int(idx_max[i])
        j_opp = int(opp_idx[i])
        if seq in train_drop_exact:
            flags.append("EXACT_TRAIN_TEST_LABEL_CONFLICT")
        if seq in test_drop_known_mislabel:
            flags.append("VERIFIED_SNAKE_VENOM_MISLABELED_0")
        if id_max[i] >= 0.90 - 1e-9 and seq not in train_drop_exact:
            flags.append("CROSS_SPLIT_GE90_IDENTITY")
        elif id_max[i] >= 0.80 - 1e-9 and seq not in train_drop_exact:
            flags.append("CROSS_SPLIT_80_TO_90_IDENTITY")
        if opp_max[i] >= 0.80 - 1e-9 and seq not in train_drop_exact:
            flags.append("CROSS_SPLIT_GE80_OPPOSITE_LABEL")
        if seq in within_removed_seqs:
            flags.append("WITHIN_TEST_GE90_REDUNDANT")
        if flags:
            cur = VERIFIED_UNIPROT_CURATION.get(seq, {})
            audit_rows.append({
                "test_csv_line": i + 2,
                "test_seq": seq,
                "test_label": int(te_labels[i]),
                "published_pred_prob": float(te_probs[i]),
                "max_train_nw_identity": round(float(id_max[i]), 4),
                "max_train_cdhit_min_identity": round(float(id_min[i]), 4),
                "nearest_train_csv_line": j_best + 2,
                "nearest_train_seq": tr_seqs[j_best],
                "nearest_train_label": int(tr_labels[j_best]),
                "max_opp_train_identity": round(float(opp_max[i]), 4),
                "nearest_opp_train_csv_line": j_opp + 2 if j_opp >= 0 else "",
                "flags": ";".join(flags),
                "uniprot_accession": cur.get("accession", ""),
                "uniprot_annotation": cur.get("protein", ""),
            })
    df_audit = pd.DataFrame(audit_rows)
    p_manifest = out_report / "train_test_conflicts_and_leakage.csv"
    df_audit.to_csv(p_manifest, index=False)

    # Verify zero leakage in generated cleaned files!
    assert len(set(df_tr_cf["sequence"]) & set(df_te_cf["sequence"])) == 0
    assert len(set(df_tr_cf["sequence"]) & set(df_te_strict90["sequence"])) == 0

    # Summary JSON
    mask_no_exact = id_max < 0.999999
    mask_ge90_same = (id_max >= 0.90 - 1e-9) & mask_no_exact
    mask_lt50 = id_max < 0.50 - 1e-9
    summary = {
        "original_files": {
            "train_sequence.csv": {
                "rows": int(len(df_tr)),
                "pos": int((tr_labels == 1).sum()),
                "neg": int((tr_labels == 0).sum()),
                "unique_seqs": int(len(set(tr_seqs))),
                "sha256": sha256_file(repo / "train_sequence.csv"),
            },
            "test_sequence.csv": {
                "rows": int(len(df_te)),
                "pos": int((te_labels == 1).sum()),
                "neg": int((te_labels == 0).sum()),
                "unique_seqs": int(len(set(te_seqs))),
                "sha256": sha256_file(repo / "test_sequence.csv"),
            },
            "predictions.csv": {
                "rows": int(len(df_pred)),
                "sha256": sha256_file(repo / "predictions.csv"),
                "metrics_all_564": calc_metrics(te_labels, te_probs),
                "metrics_excl_9_conflicts_555": calc_metrics(te_labels[mask_no_exact], te_probs[mask_no_exact]),
                "metrics_ge90_excl_exact_98": calc_metrics(te_labels[mask_ge90_same], te_probs[mask_ge90_same]),
                "metrics_lt50_low_homology_247": calc_metrics(te_labels[mask_lt50], te_probs[mask_lt50]),
            },
        },
        "audit_findings": {
            "exact_train_test_overlaps": len(exact_overlap_seqs),
            "exact_train_test_label_conflicts": len(exact_overlap_seqs),
            "cross_split_ge90_global_nw_count": int((id_max >= 0.90 - 1e-9).sum()),
            "cross_split_ge90_global_nw_pct": round(float((id_max >= 0.90 - 1e-9).mean() * 100), 2),
            "cross_split_ge90_cdhit_minlen_count": int((id_min >= 0.90 - 1e-9).sum()),
            "cross_split_ge90_cdhit_minlen_pct": round(float((id_min >= 0.90 - 1e-9).mean() * 100), 2),
            "cross_split_ge80_global_nw_count": int((id_max >= 0.80 - 1e-9).sum()),
            "cross_split_ge80_opposite_label_count": int((opp_max >= 0.80 - 1e-9).sum()),
            "test_len_10_to_17_pos": int(((te_lens <= 17) & (te_labels == 1)).sum()),
            "test_len_10_to_17_neg": int(((te_lens <= 17) & (te_labels == 0)).sum()),
            "within_test_ge90_removed_in_strict": len(within_removed_rel),
        },
        "cleaned_files": {
            "train_sequence_conflict_free.csv": {
                "rows": int(len(df_tr_cf)),
                "pos": int((df_tr_cf["label"] == 1).sum()),
                "neg": int((df_tr_cf["label"] == 0).sum()),
                "sha256": sha256_file(p_tr_cf),
            },
            "test_sequence_conflict_free.csv": {
                "rows": int(len(df_te_cf)),
                "pos": int((df_te_cf["label"] == 1).sum()),
                "neg": int((df_te_cf["label"] == 0).sum()),
                "sha256": sha256_file(p_te_cf),
            },
            "train_sequence_cdhit90_strict.csv": {
                "rows": int(len(df_tr_cf)),
                "pos": int((df_tr_cf["label"] == 1).sum()),
                "neg": int((df_tr_cf["label"] == 0).sum()),
                "sha256": sha256_file(p_tr_90),
            },
            "test_sequence_cdhit90_strict.csv": {
                "rows": int(len(df_te_strict90)),
                "pos": int((df_te_strict90["label"] == 1).sum()),
                "neg": int((df_te_strict90["label"] == 0).sum()),
                "sha256": sha256_file(p_te_90),
            },
            "test_sequence_low_homology_lt50.csv": {
                "rows": int(len(df_te_lt50)),
                "pos": int((df_te_lt50["label"] == 1).sum()),
                "neg": int((df_te_lt50["label"] == 0).sum()),
                "sha256": sha256_file(p_te_50),
            },
        },
    }
    p_sum = out_report / "dataset_audit_summary.json"
    p_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
