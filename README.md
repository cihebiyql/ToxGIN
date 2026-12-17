# ToxGIN

## Peptide Toxicity Prediction via Graph Isomorphism Networks Integrating Sequence and 3D Structure

ToxGIN represents ColabFold-predicted 3D peptide structures as residue contact graphs (`d < 8.0 Å`), enriches each residue node with **ESM2** (`esm2_t36_3B_UR50D`, 2,560-d) contextual embeddings and 553 NaN-free **AAindex1** physicochemical descriptors (3,113-d total), aggregates structural neighborhood representations with a 4-layer **Graph Isomorphism Network (GIN)**, and predicts toxicity probabilities via a 5-layer MLP classifier.

Paper: [ToxGIN: an In silico prediction model for peptide toxicity via graph isomorphism networks integrating peptide sequence and structure information](https://academic.oup.com/bib/article/25/6/bbae583/7891575) (*Briefings in Bioinformatics*, 2024, 25(6): bbae583).

![model](img/Figure_1.png)

---

## Post-Publication Data Audit, Errata & Cleaned Splits

> **Important Notice (2026-12 Update):** A comprehensive post-publication audit identified 9 exact train–test label-reversed sequences (verified Swiss-Prot toxins mislabeled as `0` in the inherited ATSE/ToxIBTL training set), cross-split homology leakage (`18.97%` of test peptides at `>= 90%` global identity to train), test length/cysteine shortcuts, several engineering bugs, and minor paper-text discrepancies.
>
> - Original root CSV files (`train_sequence.csv`, `test_sequence.csv`, `predictions.csv`) are **kept untouched** so existing Google Drive `dgl_graph.bin` archives and published Table 4 metrics remain bit-reproducible.
> - **Audited cleaned splits** (`conflict_free`, `cdhit90_strict`, `low_homology_lt50`) are provided in [`data_cleaned/`](data_cleaned/) with full provenance in [`audit_reports/`](audit_reports/) and detailed documentation in **[DATA_AUDIT_AND_ERRATA.md](DATA_AUDIT_AND_ERRATA.md)**.
> - Reproduce the audit and regenerate all cleaned splits anytime via:
>   ```bash
>   python scripts/audit_and_clean_dataset.py
>   ```

---

## Installation

```bash
pip install -r requirements.txt
```

Precomputed datasets, ColabFold PDB structures, and the originally trained checkpoint can be downloaded via the Google Drive links inside each folder's `README.md`:
- `model/README.md` → `model/best_model.pth`
- `train_structures/README.md`, `test_structures/README.md` → `<sequence>.pdb`
- `train_dataset/README.md`, `test_dataset/README.md` → `dgl_graph.bin` and `<sequence>.npz`

---

## How to Infer (Using Released Pretrained Model)

1. Place sequences in a CSV with a `sequence` column (e.g., `test_sequence.csv`) and predicted structures named `<sequence>.pdb` inside `test_structures/`.
2. Preprocess features and graphs (**keep `--aaindex-norm per_peptide` when using the originally released `model/best_model.pth`**):
   ```bash
   python predict_preprocess.py \
     --csv test_sequence.csv \
     --structures-dir test_structures \
     --out-dir test_dataset \
     --aaindex-norm per_peptide
   ```
3. Run inference (supports both GPU and CPU):
   ```bash
   python predict.py \
     --csv test_sequence.csv \
     --data-dir test_dataset \
     --model model/best_model.pth \
     --out predictions.csv
   ```
   Equivalent interactive notebooks are available in `predict_preprocess.ipynb` and `predict.ipynb`.

---

## How to Train (Recommended Cleaned & Leak-Free Protocol)

When retraining from scratch, use the audited splits in `data_cleaned/`, leak-free global AAindex1 scaling (`--aaindex-norm global`), and homology-clustered 5-fold cross-validation (`--split-mode cluster`):

```bash
# 1. Preprocess cleaned training and strict CD-HIT-90 test splits
python preprocess.py --split custom \
  --csv data_cleaned/train_sequence_cdhit90_strict.csv \
  --structures-dir train_structures \
  --out-dir train_dataset_clean \
  --aaindex-norm global

python preprocess.py --split custom \
  --csv data_cleaned/test_sequence_cdhit90_strict.csv \
  --structures-dir test_structures \
  --out-dir test_dataset_clean \
  --aaindex-norm global

# 2. Train 5-fold cluster-split CV and evaluate 5-fold ensemble on held-out test
python train.py \
  --csv data_cleaned/train_sequence_cdhit90_strict.csv \
  --data-dir train_dataset_clean \
  --test-csv data_cleaned/test_sequence_cdhit90_strict.csv \
  --test-dir test_dataset_clean \
  --split-mode cluster \
  --cluster-threshold 0.80 \
  --output-dir output_model_clean
```

---

## Ablation Note (`w/o Structures`)

In the published ablation study, **ToxGIN without 3D structures (`w/o Structures`)** retains the exact same ESM2 + AAindex1 per-residue node features, initial linear projection (`self.comp`), sum pooling over residues, and 5-layer MLP classifier (`self.classifier`), while disabling the GIN message-passing module (`self.gcn`).
