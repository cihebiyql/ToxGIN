# ToxGIN Dataset Audit, Paper Errata, and Engineering Fixes

This document records a full post-publication forensic audit of the **ToxGIN** repository and published article (*Briefings in Bioinformatics*, 2024, 25(6): bbae583; PMC11555482), together with the cleaned benchmark splits (`data_cleaned/`), provenance logs (`audit_reports/`), and code fixes committed in this update.

> **Why the original CSV files remain untouched at the repository root:**  
> The precomputed DGL graph archives hosted on Google Drive (`train_dataset/dgl_graph.bin` with 3,864 graphs; `test_dataset/dgl_graph.bin` with 564 graphs) are **positionally aligned** to `train_sequence.csv` and `test_sequence.csv`, and `predictions.csv` reproduces Table 4 of the published paper (`AUROC = 0.9172`, `AUPRC = 0.8900`, `SE = 0.8014`, `F1 = 0.8355`, `MCC = 0.6867`). Modifying the root CSVs in place would silently misalign existing Google Drive downloads. All cleaned splits are therefore provided under `data_cleaned/` and can be regenerated deterministically via `python scripts/audit_and_clean_dataset.py`.

---

## 1. Audited Dataset Issues

### 1.1 Exact Train–Test Overlap with 100% Label Reversal (9 Sequences)
Although `train_sequence.csv` (3,864 rows: 1,932 toxic / 1,932 non-toxic) and `test_sequence.csv` (564 rows: 282 toxic / 282 non-toxic) contain zero internal duplicates, zero missing values, and zero non-standard amino acids, **9 exact sequences appear in both splits with opposite labels**: `label = 0` in `train_sequence.csv` and `label = 1` in `test_sequence.csv`.

**Root cause:** Positive test candidates were deduplicated only against the 1,932 *positive* training sequences (from ATSE/ToxIBTL), omitting cross-class subtraction against the 1,932 *negative* training sequences.

**Primary-source Swiss-Prot (UniProtKB reviewed) verification confirms all 9/9 are genuine venom toxins (`KW-0800:Toxin`) that were mislabeled as `0` in the inherited ATSE/ToxIBTL training set:**

| Test Line | Train Line | Sequence | Swiss-Prot Accession & Protein | Published `predictions.csv` Prob |
|---:|---:|---|---|---:|
| 2 | 3279 | `GFMDLIKKAGGWLKKKGPALIKAALQE` | `P0DSI9` U1-poneritoxin-Na3b (*Neoponera apicalis*) | `4.24e-09` |
| 71 | 2997 | `MSAEALADPKADPLAGPNPDADPEAINLKAIAALAKKLLG` | `A0SPI0` Mastoparan-like peptide 12c (*Vespa magnifica*) | `3.79e-09` |
| 90 | 2773 | `GWRDWLKKGKEWIKAKGPGIVKAALKAAVQ` | `P0DSJ0` U1-poneritoxin-Ni3b (*Neoponera inversa*) | `1.55e-06` |
| 96 | 3832 | `GWKDWLNKGKEWLKKKGPGIMKAALKAATQ` | `P82416` M-poneritoxin-Ng3c (*Neoponera goeldii*) | `2.07e-07` |
| 185 | 2784 | `GWKDWAKKAGGWLKKKGPGMAKAALKAAMQ` | `P82414` M-poneritoxin-Ng3a (*Neoponera goeldii*) | `8.52e-09` |
| 206 | 3730 | `GIWGTALKWGVKLLPKLVGMAQTKKQ` | `P82426` M-poneritoxin-Ng1d (*Neoponera goeldii*) | `1.09e-05` |
| 267 | 3837 | `FIGTALGIASAIPAIVKLFK` | `P82428` M-poneritoxin-Ng1f (*Neoponera goeldii*) | `1.89e-06` |
| 281 | 3462 | `GCRQCGGGCNKHGKCINGKCKCY` | `P0C8X6`/`P0C8L2` Potassium channel toxin alpha-KTx 13.4 (*Tityus stigmurus*) | `1.48e-06` |
| 282 | 3684 | `SIKEKICKIIEAKIGKKPPFCP` | `P0C1R2` Sylverin (*Protonectarina sylveirae*) | `3.67e-06` |

Because the model memorized these 9 sequences as `0` during training, it predicted **0/9** correctly on the test set (all probabilities `<= 1.1e-5`). Excluding just these 9 conflicting entries raises published test metrics from `AUROC = 0.9172 / F1 = 0.8355 / MCC = 0.6867` to `AUROC = 0.9262 / F1 = 0.8496 / MCC = 0.7123`.

### 1.2 Cross-Split Homology Leakage (CD-HIT 90% Was Run Within Test Only, Not Against Train)
The paper states that CD-HIT (90% identity) was applied to remove redundant test sequences. Exhaustive exact Needleman–Wunsch (NW) global alignment over all `564 × 3,864 = 2,179,296` train–test pairs reveals that CD-HIT was executed *within* the candidate test set rather than *against* the training set (`cd-hit-2d`):

- **Cross-split `>= 90%` global NW identity (`matches / max(L1, L2)`):** **107 / 564 (18.97%)** test peptides (88 toxic, 19 non-toxic; 95 same-label near-duplicates up to 97.96% identity + 12 opposite-label conflicts).
- **Cross-split `>= 90%` CD-HIT short-sequence identity (`matches / min(L1, L2)`):** **154 / 564 (27.30%)** test peptides, including 31 exact or exact-substring matches.
- **Cross-split `>= 80%` global NW identity:** **165 / 564 (29.26%)** (150 same-label + 15 opposite-label conflicts).
- **Notable mislabeled near-duplicate in test:** `test_sequence.csv` line 478 (`NLMQFELLIMKVAGRSGIVWYSDY`, `label = 0`) is Swiss-Prot `P82895` (*Acidic phospholipase A2 4* from bamboo pit viper *Trimeresurus stejnegeri* venom), sharing **95.8% identity** (1 C-terminal residue difference) with `train_sequence.csv` line 1813 (`P0DJP9`, `label = 1`). It entered the negative pool solely because `P82895` lacked the `KW-0800` keyword tag.
- **Within-test residual `>= 90%` redundancy:** 3 positive pairs inside `test_sequence.csv` still share `>= 90%` global NW identity (e.g., lines 72 & 141: `GCCSDPRCAWRC` vs `GCCSDKRCAWRC`, 91.7%), likely due to default CD-HIT word-size filtering on short peptides.
- **5-fold CV random-split leakage:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=3407)` places **27.85% (1,076 / 3,864)** of training sequences within `>= 80%` identity of another fold (`45.24%` at `>= 70%`).

**Impact on published `predictions.csv` stratified by max train NW identity:**

| Test Stratum | n (Pos / Neg) | AUROC | AUPRC | F1 | MCC | SE | SP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full test set (`test_sequence.csv`) | 564 (282 / 282) | 0.9172 | 0.8900 | 0.8355 | 0.6867 | 0.8014 | 0.8830 |
| `>= 90%` train identity (excl. 9 exact conflicts) | 98 (79 / 19) | **0.9843** | **0.9957** | **0.9811** | **0.9006** | 0.9873 | 0.8947 |
| `50%–80%` train identity | 152 (83 / 69) | 0.9445 | 0.9311 | 0.8462 | 0.6913 | 0.7952 | 0.8986 |
| **`< 50%` train identity (low-homology OOD)** | **247 (81 / 166)** | **0.8425** | **0.5947** | **0.6875** | **0.5379** | **0.6790** | **0.8554** |

### 1.3 Benchmark Sampling Bias & Shortcut Signals (Length & Cysteine Confounding)
- **Severe length mismatch in `test_sequence.csv`:** Random subsampling of 282 negatives from UniProt without length-matching resulted in a **12.06 aa mean length gap** (toxic mean `27.01` vs non-toxic mean `39.07`). In the **10–17 aa** bin, `test_sequence.csv` contains **89 toxic and 0 non-toxic peptides (100% positive)**; in the 46–50 aa bin, only 20/99 (20.2%) are toxic.
- **Trivial shortcut baselines trained strictly on `train_sequence.csv` and tested on `test_sequence.csv`:**
  - **Length alone** (1 feature, `-len(seq)`): `AUROC = 0.7951`, `AUPRC = 0.8185`, `MCC = 0.4124`.
  - **Cysteine fraction + Length** (2 features): `AUROC = 0.8191`, `AUPRC = 0.8181`, `MCC = 0.4206`.
- **Cysteine-rich venom bias:** Train toxic peptides average **15.51% Cys** vs **3.37%** for non-toxic (`test`: 12.01% vs 4.03%). On `Cys == 0` test peptides (`n = 238`), ToxGIN sensitivity drops to **51.76%** (41/85 toxic peptides missed); on `Cys >= 4` (`n = 195`), sensitivity is **97.90%** while specificity drops to **65.38%**.
- **Probability overconfidence:** In `predictions.csv`, **467 / 564 (82.8%)** outputs are saturated at `< 0.001` (271) or `> 0.999` (196, including 131 exact `1.0`), yielding `ECE = 0.1474` and `Brier = 0.1471`.

---

## 2. Published Paper (`bbae583`, PMC11555482) Textual & Reporting Errata

1. **Classifier layer count & Dropout placement:** The text (*Overview* & *Classification module*) describes "four fully connected layers" with Dropout applied *after* each fully connected layer. Both `train.py` and Figure 1C (`×5`) actually use **five** `Linear` layers (`5120 → 5120 → 3000 → 2000 → 1000 → 1`, ~61.18M total parameters) with `Dropout(0.5)` applied **before** each `Linear` layer.
2. **Cross-validation fold count:** *Model effectiveness evaluation* and Figure 2 describe **10-fold CV** (used for traditional ML feature comparisons), whereas *Analysis of computational complexity* (80:20 split) and `train.py` use **5-fold CV**.
3. **Minor textual typos in the published article:**
   - *Results — Comparison of sequence features*: reads *"four metrics (SE, AUROC, AUPRC, F1, MCC)"* while listing **five** metrics.
   - *Abbreviations*: lists `ASDC, Pseudo-amino Acid Composition` (duplicating `Pse-AAC`); ASDC stands for **Adaptive Skip Dipeptide Composition** as defined in Methods.
4. **Undocumented preprocessing details:**
   - Residue 3D coordinates `r_i` in `preprocess.py` are **all-atom residue centroids** (`groupby('residue_number').mean()`), not `Cα`/`Cβ` coordinates, and `distance < 8.0` implicitly includes self-loops (`d_ii = 0`).
   - The original `preprocess.py` normalized AAindex1 features with **per-peptide `MinMaxScaler()`** rather than a fixed global amino-acid scale (now configurable via `--aaindex-norm {global,per_peptide}`).
5. **Table 4 percentage-gain conventions & baselines:**
   - In *Results — Comparison with existing models*, AUROC gains (`+5.56%` vs ToxIBTL, `+4.30%` vs tAMPer) are **absolute percentage-point differences**, whereas AUPRC/SE/F1/MCC gains (`+3.50%`, `+10.23%`, `+4.61%`, `+13.36%`, etc.) are **relative percentage increases**.
   - In Table 4, replicated `ATSE` scored `AUROC = 0.4734` (below random `0.50`), suggesting a reproduction/label-alignment anomaly in that baseline run.
   - Single-run best metrics were reported on the test set without multi-seed mean ± SD; `train.py` now logs fold mean ± SD and 5-fold ensemble predictions automatically.
6. **`w/o Structures` ablation clarification (GitHub Issue #4):** Disables GIN message-passing layers while retaining ESM2 + AAindex node features, linear projection, sum readout, and the MLP classifier.

---

## 3. Cleaned Datasets (`data_cleaned/`) & Code Fixes Summary

| File | Rows (Pos / Neg) | Description |
|---|---:|---|
| `data_cleaned/train_sequence_conflict_free.csv` | 3,855 (1,932 / 1,923) | Removes the 9 Swiss-Prot verified toxins mislabeled as `0` from train. |
| `data_cleaned/test_sequence_conflict_free.csv` | 563 (282 / 281) | Zero exact train–test overlap; removes confirmed snake-venom PLA2 `P82895` mislabeled as `0`. |
| `data_cleaned/train_sequence_cdhit90_strict.csv` | 3,855 (1,932 / 1,923) | Paired training set for strict `<90%` cross-split evaluation. |
| `data_cleaned/test_sequence_cdhit90_strict.csv` | 462 (199 / 263) | Removes all test sequences with `>=90%` global NW identity to train, `>=80%` opposite-label conflicts, and within-test `>=90%` redundancies. |
| `data_cleaned/test_sequence_low_homology_lt50.csv` | 248 (82 / 166) | Hard low-homology (`<50%` global NW identity to train) evaluation subset. |
| `audit_reports/train_test_conflicts_and_leakage.csv` | 166 flagged rows | Line-by-line provenance manifest with identities, UniProt IDs, and published probabilities. |
| `audit_reports/dataset_audit_summary.json` | JSON ledger | SHA-256 checksums and stratified evaluation metrics. |

> **Important:** When switching from `train_sequence.csv` / `test_sequence.csv` to any cleaned CSV under `data_cleaned/`, re-run `preprocess.py` against the cleaned CSV so `dgl_graph.bin` and `manifest.json` match the exact sequence order.
