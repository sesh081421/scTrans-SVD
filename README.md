# scTrans-SVD

Official code for **scTrans-SVD**, a low-rank Transformer framework for label-limited single-cell cell type annotation.

scTrans-SVD is designed for settings where many cells have measured scRNA-seq expression profiles but only a limited subset has trusted labels for supervised training. The method retains measured expression while adding a split-specific low-rank transcriptomic representation learned from model-training expression profiles. These two representations provide complementary evidence for closed-label cell type prediction.


## Method Summary

For each train/test split, scTrans-SVD fits preprocessing and an SVD-initialized matrix factorization model using only model-training expression profiles. The model keeps two aligned inputs: the measured expression profile and an MF-reconstructed low-rank representation.

Both inputs are partitioned into matched gene-subvector tokens and passed through a shared Transformer classifier. The final cell-type prediction is obtained by fixed logit averaging of the measured-expression and reconstructed-representation branches. This design uses low-rank transcriptomic structure as complementary information while retaining the measured expression profile as a separate input.

## Repository Layout

```text
src/sctrans_svd/          Model, preprocessing, MF/SVD, CV, and utilities
scripts/run_sctrans.py   Main limited-label experiment runner
data/                    Dataset download note and optional local data location
examples/                Example commands
```

## Installation

```bash
git clone <repo-url>
cd scTrans-SVD

python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
```

`python -m pip install -e .` installs scTrans-SVD in editable mode and installs the dependencies listed in `pyproject.toml`. Users who prefer an explicit dependency step can run:

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

For GPU runs, install a PyTorch build compatible with your CUDA version before installing the package. GPU execution is used automatically when PyTorch detects CUDA.

## Data

The processed benchmark datasets are distributed separately because of file size. Download them from Google Drive:

```text
https://drive.google.com/drive/folders/12irUgN0a1VDTP9WZkTh4KnoxbKw2UutZ?usp=drive_link
```

After downloading, place the dataset directory at the repository root:

```text
scTrans-SVD/
  dataset/
    baron/
      baron_data.csv
      labels.csv
    pbmc3k/
      pbmc3k_data.csv
      labels.csv
```

Each expression file should contain cells as rows and genes as columns, with cell IDs in the first column. `labels.csv` should contain one cell-type label column. Supported label column names include `cell_type`, `label`, or the legacy `cell_id` label column.

The manuscript benchmark used `Fujii`, `baron`, `muraro`, `Segerstolpe`, `cbmc`, `pbmc3k`, `bmcite`, `carey`, `Xu`, `Selewa`, `brosens`, `jiang`, and `loureiro`.

## Run scTrans-SVD

Run the paper-style strict total-label 10% benchmark after placing the downloaded data under `dataset/`:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_sctrans.py \
  --data-root dataset \
  --output-root results_sctrans \
  --seeds 4 14 24 34 44 \
  --fractions 0.1 \
  --label-budget-protocol strict_total \
  --budget-validation-fraction 0.2 \
  --n-splits 5
```

`--fractions` accepts any value in `(0, 1]`, so the same runner can evaluate other label budgets, such as `--fractions 0.05 0.2 1.0`.

Run selected datasets by name:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_sctrans.py \
  --data-root dataset \
  --datasets baron pbmc3k Xu \
  --output-root results_sctrans_subset
```

Run a quick smoke check:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_sctrans.py \
  --dataset-dir dataset/baron \
  --output-root results_sctrans_quick \
  --seeds 4 \
  --fractions 0.1 \
  --n-splits 3 \
  --n-epochs 3
```

## Outputs

The runner writes per-dataset outputs under the selected `--output-root`:

```text
results_sctrans/
  seed_4/
    frac_0p10/
      scTrans/
        baron/
          fold_metrics.csv
          labeled_class_coverage.csv
          cv_summary.json
```

Aggregate summaries are written at the output root:

```text
seed_scores_long.csv
dataset_fraction_summary.csv
fraction_model_summary.csv
```

## Model and Protocol

- HVGs: `2000`
- Matrix-factorization rank: `48`
- SVD initialization rank: `48`
- Gene-subvector length: `512`
- Gene ordering: k-means over MF gene factors
- Classifier: shared Transformer branch encoder and `Linear -> ReLU -> Linear` head
- Fusion: fixed average of measured-branch and reconstructed-branch logits
- Objective: `CE(z_fused, y) + 0.5 * symmetric_KL(z_reconstructed, z_measured)`
- Class balancing: effective-number weighting

The default `strict_total` protocol defines the label fraction over the outer training pool. It first reveals one class-aware label pool subject to the requested total budget, then reserves 20% of that revealed pool for validation and uses the remainder for supervised optimization. Consequently, optimization and validation labels together constitute the total label access. Test labels are used only for final fold evaluation. Remaining outer-training cells may contribute unlabeled expression for low-rank representation learning and branch consistency.

Per-fold label usage is recorded in `label_budget_accounting.csv`; the identities and optimization/validation allocation of revealed cells are recorded in `revealed_label_pool.csv`. Class-wise minimum sampling can make the realized fraction slightly exceed the requested fraction for small datasets or rare classes. The previous behavior remains available as `--label-budget-protocol legacy_extra_validation` for backward reproduction only.

## Terminology

Use **measured expression** for the observed scRNA-seq profile and **MF-reconstructed representation** or **low-rank reconstructed representation** for the auxiliary branch. The released implementation uses fixed logit fusion and does not use a learned fusion gate.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).

## Citation

If you use this repository before the manuscript is published, cite the repository and describe the method as:

```text
scTrans-SVD, a dual-representation low-rank Transformer that combines measured
expression with a split-specific MF-reconstructed transcriptomic representation
for label-limited single-cell annotation.
```

Add the final paper citation here after publication.
