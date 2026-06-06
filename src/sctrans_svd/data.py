from __future__ import annotations

import glob
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd
import scanpy as sc

from .config import ExperimentConfig
from .utils import pad_missing_columns


@dataclass
class LoadedDataset:
    name: str
    expression: pd.DataFrame
    labels: pd.Series
    cell_ids: np.ndarray
    label_names: List[str]
    encoded_labels: np.ndarray


def find_dataset_dirs(dataset_root: str, expr_pattern: str, label_file_name: str) -> list[Path]:
    root = Path(dataset_root)
    expr_files = glob.glob(str(root / "**" / expr_pattern), recursive=True)
    dataset_dirs: list[Path] = []
    for expr in expr_files:
        expr_path = Path(expr)
        if (expr_path.parent / label_file_name).exists():
            dataset_dirs.append(expr_path.parent)
    return sorted(set(dataset_dirs))


def _detect_label_column(labels_df: pd.DataFrame, preferred: str) -> str:
    if preferred in labels_df.columns:
        return preferred
    if "cell_type" in labels_df.columns:
        return "cell_type"
    if labels_df.shape[1] == 1:
        return labels_df.columns[0]
    raise ValueError(f"Could not determine label column. Available columns: {list(labels_df.columns)}")




def _make_index_unique(index: pd.Index) -> pd.Index:
    values = index.astype(str).tolist()
    counts: dict[str, int] = {}
    unique_values: list[str] = []
    for value in values:
        k = counts.get(value, 0)
        if k == 0:
            unique_values.append(value)
        else:
            unique_values.append(f"{value}-{k}")
        counts[value] = k + 1
    return pd.Index(unique_values, dtype=str)


def load_dataset(dataset_dir: str | Path, cfg: ExperimentConfig) -> LoadedDataset:
    dataset_dir = Path(dataset_dir)
    dataset_name = dataset_dir.name
    expr_files = list(dataset_dir.glob(cfg.expr_file_pattern))
    if not expr_files:
        raise FileNotFoundError(f"No expression file matching {cfg.expr_file_pattern} in {dataset_dir}")
    expr_path = expr_files[0]
    label_path = dataset_dir / cfg.label_file_name
    if not label_path.exists():
        raise FileNotFoundError(f"Missing labels file: {label_path}")

    expr_df = pd.read_csv(expr_path, index_col=0)
    labels_df = pd.read_csv(label_path)
    label_col = _detect_label_column(labels_df, cfg.label_column)
    labels = labels_df[label_col].astype(str).copy()

    # Auto-transpose if needed.
    if len(labels) != expr_df.shape[0]:
        if len(labels) == expr_df.shape[1]:
            expr_df = expr_df.T
        else:
            raise ValueError(
                f"{dataset_name}: labels={len(labels)} do not match expression rows={expr_df.shape[0]} "
                f"or columns={expr_df.shape[1]}"
            )

    expr_df.index = expr_df.index.astype(str)
    expr_df.columns = expr_df.columns.astype(str).str.strip()

    if expr_df.index.has_duplicates:
        expr_df.index = _make_index_unique(pd.Index(expr_df.index))

    labels = labels.reset_index(drop=True)
    labels.index = expr_df.index

    unique_label_count = labels.nunique(dropna=False)
    if len(labels) > 0 and unique_label_count >= max(10, int(0.5 * len(labels))):
        raise ValueError(
            f"{dataset_name}: labels.csv appears to contain mostly unique values "
            f"({unique_label_count}/{len(labels)} unique). This usually means cell IDs were written "
            f"instead of cell type labels."
        )

    cat = pd.Categorical(labels)
    label_names = list(cat.categories)
    encoded = cat.codes.astype(np.int64)

    return LoadedDataset(
        name=dataset_name,
        expression=expr_df,
        labels=labels,
        cell_ids=expr_df.index.to_numpy(),
        label_names=label_names,
        encoded_labels=encoded,
    )


def subset_dataset(dataset: LoadedDataset, indices: np.ndarray) -> LoadedDataset:
    expr = dataset.expression.iloc[indices].copy()
    labels = dataset.labels.iloc[indices].copy()
    cell_ids = expr.index.to_numpy()
    cat = pd.Categorical(labels, categories=dataset.label_names)
    return LoadedDataset(
        name=dataset.name,
        expression=expr,
        labels=labels,
        cell_ids=cell_ids,
        label_names=list(dataset.label_names),
        encoded_labels=cat.codes.astype(np.int64),
    )


def make_adata(expr_df: pd.DataFrame, labels: pd.Series) -> sc.AnnData:
    expr_df = expr_df.copy()
    expr_df.index = expr_df.index.astype(str)
    if expr_df.index.has_duplicates:
        expr_df.index = _make_index_unique(pd.Index(expr_df.index))

    labels = pd.Series(labels.astype(str).values, index=expr_df.index, name="cell_type")

    adata = sc.AnnData(expr_df)
    adata.obs_names = expr_df.index.astype(str)
    adata.var_names = expr_df.columns.astype(str)
    adata.var_names_make_unique()
    adata.obs["cell_type"] = labels.astype(str).values
    return adata


def qc_normalize_log1p(adata: sc.AnnData, cfg: ExperimentConfig, filter_cells_by_mt: bool = True) -> sc.AnnData:
    adata = adata.copy()
    sc.pp.filter_genes(adata, min_cells=1)
    adata.var["mt"] = adata.var_names.str.upper().str.startswith(cfg.mt_prefix.upper())
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
    if filter_cells_by_mt:
        adata = adata[adata.obs["pct_counts_mt"] < cfg.mt_pct_max, :].copy()
    sc.pp.normalize_total(adata, target_sum=cfg.normalize_target_sum)
    sc.pp.log1p(adata)
    return adata


def fit_train_preprocessor(train_split: LoadedDataset, cfg: ExperimentConfig) -> tuple[sc.AnnData, list[str]]:
    train_adata = make_adata(train_split.expression, train_split.labels)
    train_adata = qc_normalize_log1p(train_adata, cfg)
    n_top = min(cfg.n_top_genes, train_adata.n_vars)
    sc.pp.highly_variable_genes(train_adata, n_top_genes=n_top)
    train_adata = train_adata[:, train_adata.var["highly_variable"]].copy()
    selected_genes = train_adata.var_names.tolist()
    return train_adata, selected_genes


def transform_eval_split(eval_split: LoadedDataset, selected_genes: Sequence[str], cfg: ExperimentConfig) -> sc.AnnData:
    eval_adata = make_adata(eval_split.expression, eval_split.labels)
    eval_adata = qc_normalize_log1p(eval_adata, cfg, filter_cells_by_mt=False)
    eval_labels = eval_adata.obs["cell_type"].astype(str).copy()
    eval_df = pd.DataFrame(
        eval_adata.X if not hasattr(eval_adata.X, "toarray") else eval_adata.X.toarray(),
        index=eval_adata.obs_names,
        columns=eval_adata.var_names,
    )
    eval_df = pad_missing_columns(eval_df, selected_genes, fill_value=0.0)
    eval_adata = sc.AnnData(eval_df)
    eval_adata.obs_names = eval_df.index.astype(str)
    eval_adata.var_names = eval_df.columns.astype(str)
    eval_adata.obs["cell_type"] = eval_labels.reindex(eval_df.index).astype(str).values
    return eval_adata
