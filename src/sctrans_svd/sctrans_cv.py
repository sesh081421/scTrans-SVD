from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split

from .config import ExperimentConfig
from .data import load_dataset, subset_dataset
from .model import evaluate_dual_view, train_one_model
from .pipeline import build_dualview_dataloader, prepare_split_artifacts
from .utils import ensure_dir, get_safe_stratify_labels, set_seed, write_json

UNLABELED_INDEX = -100


def encode_labels_with_mapping(labels_series: pd.Series, label_names: list[str]) -> np.ndarray:
    cat = pd.Categorical(labels_series.astype(str), categories=label_names)
    codes = cat.codes.astype(np.int64)
    if np.any(codes < 0):
        unknown = sorted(set(labels_series.astype(str)) - set(label_names))
        raise ValueError(f"Encountered labels outside mapping: {unknown}")
    return codes


def effective_n_splits(y: np.ndarray, requested: int) -> int:
    y = np.asarray(y).reshape(-1)
    _, counts = np.unique(y, return_counts=True)
    min_count = int(np.min(counts)) if counts.size else 0
    if min_count < 2:
        raise ValueError(
            f"At least one class has fewer than 2 samples (min_count={min_count}); stratified CV is not possible."
        )
    return max(2, min(int(requested), min_count))


def select_labeled_mask(
    encoded_labels: np.ndarray,
    labeled_fraction: float,
    min_labeled_per_class: int,
    seed: int,
) -> np.ndarray:
    y = np.asarray(encoded_labels, dtype=np.int64).reshape(-1)
    if not 0.0 < labeled_fraction <= 1.0:
        raise ValueError(f"labeled_fraction must be in (0, 1], got {labeled_fraction}")

    if labeled_fraction >= 1.0:
        return np.ones(len(y), dtype=bool)

    rng = np.random.default_rng(seed)
    labeled_mask = np.zeros(len(y), dtype=bool)
    for class_id in np.unique(y):
        class_idx = np.where(y == class_id)[0]
        target = int(math.ceil(len(class_idx) * float(labeled_fraction)))
        target = max(int(min_labeled_per_class), target)
        target = min(len(class_idx), target)
        chosen = rng.choice(class_idx, size=target, replace=False)
        labeled_mask[chosen] = True
    return labeled_mask


def summarize_label_mask(
    encoded_labels: np.ndarray,
    labeled_mask: np.ndarray,
    label_names: list[str],
) -> list[dict]:
    rows = []
    for class_id, class_name in enumerate(label_names):
        class_mask = encoded_labels == class_id
        rows.append(
            {
                "class_id": int(class_id),
                "class_name": class_name,
                "n_train": int(class_mask.sum()),
                "n_labeled": int(np.logical_and(class_mask, labeled_mask).sum()),
            }
        )
    return rows


def limited_label_summary_row(
    dataset_name: str,
    model_name: str,
    effective_splits: int,
    fold_df: pd.DataFrame,
) -> dict:
    return {
        "dataset": dataset_name,
        "model": model_name,
        "n_folds": int(effective_splits),
        "labeled_fraction_mean": float(fold_df["labeled_fraction_actual"].mean()),
        "n_labeled_mean": float(fold_df["n_labeled"].mean()),
        "accuracy_mean": float(fold_df["accuracy"].mean()),
        "accuracy_std": float(fold_df["accuracy"].std(ddof=1) if len(fold_df) > 1 else 0.0),
        "f1_mean": float(fold_df["f1"].mean()),
        "f1_std": float(fold_df["f1"].std(ddof=1) if len(fold_df) > 1 else 0.0),
        "auroc_mean": float(fold_df["auroc"].mean()),
        "auroc_std": float(fold_df["auroc"].std(ddof=1) if len(fold_df) > 1 else 0.0),
    }


def run_sctrans_limited_label_cv(
    dataset_dir: str | Path,
    cfg: ExperimentConfig,
    labeled_fraction: float,
    min_labeled_per_class: int,
    output_root: str | Path,
    model_name: str = "scTrans",
) -> pd.DataFrame:
    cfg = cfg.resolve()
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = load_dataset(dataset_dir, cfg)
    out_dir = ensure_dir(Path(output_root) / dataset.name)
    effective_splits = effective_n_splits(dataset.encoded_labels, cfg.n_splits)
    skf = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=cfg.seed)

    fold_rows: list[dict] = []
    label_coverage_rows: list[dict] = []

    for fold_idx, (trainval_idx, test_idx) in enumerate(skf.split(dataset.expression, dataset.encoded_labels), start=1):
        print(
            f"  [scTrans][{dataset.name}] fold {fold_idx}/{effective_splits} | "
            f"labeled_fraction={labeled_fraction:.2f}"
        )
        trainval_split = subset_dataset(dataset, trainval_idx)
        test_split = subset_dataset(dataset, test_idx)
        inner_stratify = get_safe_stratify_labels(trainval_split.encoded_labels)
        inner_train_idx, val_idx = train_test_split(
            np.arange(len(trainval_split.encoded_labels)),
            test_size=cfg.val_split_ratio,
            random_state=cfg.seed,
            stratify=inner_stratify,
        )
        train_split = subset_dataset(trainval_split, inner_train_idx)
        val_split = subset_dataset(trainval_split, val_idx)

        train_bundle = prepare_split_artifacts(train_split, val_split, cfg, device=device, prefit=None)
        prefit = train_bundle["prefit"]
        test_bundle = prepare_split_artifacts(train_split, test_split, cfg, device=device, prefit=prefit)

        y_train_true = encode_labels_with_mapping(pd.Series(train_bundle["train_labels"]), dataset.label_names)
        y_val = encode_labels_with_mapping(pd.Series(train_bundle["eval_labels"]), dataset.label_names)
        y_test = encode_labels_with_mapping(pd.Series(test_bundle["eval_labels"]), dataset.label_names)

        labeled_mask = select_labeled_mask(
            y_train_true,
            labeled_fraction=labeled_fraction,
            min_labeled_per_class=min_labeled_per_class,
            seed=cfg.seed + fold_idx,
        )
        y_train_masked = y_train_true.copy()
        y_train_masked[~labeled_mask] = UNLABELED_INDEX

        for row in summarize_label_mask(y_train_true, labeled_mask, dataset.label_names):
            row["fold"] = int(fold_idx)
            label_coverage_rows.append(row)

        train_loader = build_dualview_dataloader(
            train_bundle["train_reconstructed"],
            train_bundle["train_measured"],
            y_train_masked,
            batch_size=cfg.batch_size,
            shuffle=True,
        )
        train_eval_loader = build_dualview_dataloader(
            train_bundle["train_reconstructed"][labeled_mask],
            train_bundle["train_measured"][labeled_mask],
            y_train_true[labeled_mask],
            batch_size=cfg.batch_size,
            shuffle=False,
        )
        val_loader = build_dualview_dataloader(
            train_bundle["eval_reconstructed"],
            train_bundle["eval_measured"],
            y_val,
            batch_size=cfg.batch_size,
            shuffle=False,
        )
        test_loader = build_dualview_dataloader(
            test_bundle["eval_reconstructed"],
            test_bundle["eval_measured"],
            y_test,
            batch_size=cfg.batch_size,
            shuffle=False,
        )

        relation_matrix = torch.tensor(prefit["relation_matrix"], dtype=torch.float32, device=device)
        model = train_one_model(
            train_loader=train_loader,
            val_loader=val_loader,
            relation_matrix=relation_matrix,
            num_classes=len(dataset.label_names),
            cfg=cfg,
            device=device,
            train_eval_loader=train_eval_loader,
        )
        test_metrics = evaluate_dual_view(
            model,
            test_loader,
            relation_matrix,
            num_classes=len(dataset.label_names),
            cfg=cfg,
            device=device,
        )
        fold_rows.append(
            {
                "dataset": dataset.name,
                "model": model_name,
                "fold": fold_idx,
                "labeled_fraction_target": float(labeled_fraction),
                "labeled_fraction_actual": float(labeled_mask.mean()),
                "n_train": int(len(y_train_true)),
                "n_labeled": int(labeled_mask.sum()),
                "accuracy": float(test_metrics["accuracy"]),
                "precision": float(test_metrics["precision"]),
                "recall": float(test_metrics["recall"]),
                "f1": float(test_metrics["f1"]),
                "auroc": float(test_metrics["auroc"]),
            }
        )

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(out_dir / "fold_metrics.csv", index=False)
    pd.DataFrame(label_coverage_rows).to_csv(out_dir / "labeled_class_coverage.csv", index=False)
    summary_row = limited_label_summary_row(dataset.name, model_name, effective_splits, fold_df)
    write_json(summary_row, out_dir / "cv_summary.json")
    write_json(
        {
            "dataset": dataset.name,
            "model": model_name,
            "labeled_fraction": labeled_fraction,
            "min_labeled_per_class": min_labeled_per_class,
            "n_splits": effective_splits,
            "output_dir": str(out_dir),
        },
        out_dir / "run_config.json",
    )
    return pd.DataFrame([summary_row])
