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


def split_strict_total_label_budget(
    encoded_labels: np.ndarray,
    labeled_fraction: float,
    min_labeled_per_class: int,
    validation_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split one revealed-label budget into optimization and validation masks."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError(
            f"validation_fraction must be in (0, 1), got {validation_fraction}"
        )

    y = np.asarray(encoded_labels, dtype=np.int64).reshape(-1)
    revealed_mask = select_labeled_mask(
        y,
        labeled_fraction=labeled_fraction,
        min_labeled_per_class=min_labeled_per_class,
        seed=seed,
    )
    validation_mask = np.zeros(len(y), dtype=bool)
    rng = np.random.default_rng(seed + 104_729)
    for class_id in np.unique(y):
        class_revealed_idx = np.where(np.logical_and(y == class_id, revealed_mask))[0]
        if len(class_revealed_idx) < 2:
            continue
        n_validation = int(math.ceil(len(class_revealed_idx) * validation_fraction))
        n_validation = min(max(1, n_validation), len(class_revealed_idx) - 1)
        chosen = rng.choice(class_revealed_idx, size=n_validation, replace=False)
        validation_mask[chosen] = True

    optimization_mask = np.logical_and(revealed_mask, ~validation_mask)
    return optimization_mask, validation_mask, revealed_mask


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
        "total_labeled_fraction_mean": float(
            fold_df["total_labeled_fraction_actual"].mean()
        ),
        "n_labeled_mean": float(fold_df["n_labeled"].mean()),
        "n_total_labels_revealed_mean": float(
            fold_df["n_total_labels_revealed"].mean()
        ),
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
    label_budget_protocol: str = "strict_total",
    budget_validation_fraction: float = 0.2,
) -> pd.DataFrame:
    cfg = cfg.resolve()
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if label_budget_protocol not in {"strict_total", "legacy_extra_validation"}:
        raise ValueError(f"Unsupported label_budget_protocol: {label_budget_protocol}")

    dataset = load_dataset(dataset_dir, cfg)
    out_dir = ensure_dir(Path(output_root) / dataset.name)
    effective_splits = effective_n_splits(dataset.encoded_labels, cfg.n_splits)
    skf = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=cfg.seed)

    fold_rows: list[dict] = []
    label_coverage_rows: list[dict] = []
    label_accounting_rows: list[dict] = []
    revealed_label_rows: list[dict] = []

    for fold_idx, (trainval_idx, test_idx) in enumerate(skf.split(dataset.expression, dataset.encoded_labels), start=1):
        print(
            f"  [scTrans][{dataset.name}] fold {fold_idx}/{effective_splits} | "
            f"labeled_fraction={labeled_fraction:.2f}"
        )
        trainval_split = subset_dataset(dataset, trainval_idx)
        test_split = subset_dataset(dataset, test_idx)
        if label_budget_protocol == "strict_total":
            optimization_mask_outer, validation_mask_outer, revealed_mask_outer = (
                split_strict_total_label_budget(
                    trainval_split.encoded_labels,
                    labeled_fraction=labeled_fraction,
                    min_labeled_per_class=min_labeled_per_class,
                    validation_fraction=budget_validation_fraction,
                    seed=cfg.seed + fold_idx,
                )
            )
            inner_train_idx = np.where(~validation_mask_outer)[0]
            val_idx = np.where(validation_mask_outer)[0]
            selected_optimization_ids = trainval_split.cell_ids[optimization_mask_outer]
            for outer_idx in np.where(revealed_mask_outer)[0]:
                class_id = int(trainval_split.encoded_labels[outer_idx])
                revealed_label_rows.append(
                    {
                        "fold": int(fold_idx),
                        "cell_id": str(trainval_split.cell_ids[outer_idx]),
                        "class_id": class_id,
                        "class_name": str(dataset.label_names[class_id]),
                        "allocation": (
                            "validation" if validation_mask_outer[outer_idx] else "optimization"
                        ),
                    }
                )
        else:
            inner_stratify = get_safe_stratify_labels(trainval_split.encoded_labels)
            inner_train_idx, val_idx = train_test_split(
                np.arange(len(trainval_split.encoded_labels)),
                test_size=cfg.val_split_ratio,
                random_state=cfg.seed,
                stratify=inner_stratify,
            )
            selected_optimization_ids = None
            validation_mask_outer = None
            revealed_mask_outer = None
        train_split = subset_dataset(trainval_split, inner_train_idx)
        val_split = subset_dataset(trainval_split, val_idx)

        train_bundle = prepare_split_artifacts(train_split, val_split, cfg, device=device, prefit=None)
        prefit = train_bundle["prefit"]
        test_bundle = prepare_split_artifacts(train_split, test_split, cfg, device=device, prefit=prefit)

        y_train_true = encode_labels_with_mapping(pd.Series(train_bundle["train_labels"]), dataset.label_names)
        y_val = encode_labels_with_mapping(pd.Series(train_bundle["eval_labels"]), dataset.label_names)
        y_test = encode_labels_with_mapping(pd.Series(test_bundle["eval_labels"]), dataset.label_names)

        if label_budget_protocol == "strict_total":
            labeled_mask = np.isin(
                train_bundle["train_cell_ids"].astype(str),
                selected_optimization_ids.astype(str),
            )
            n_optimization_labels_selected = int(optimization_mask_outer.sum())
            n_validation_labels = int(validation_mask_outer.sum())
            n_total_labels_revealed = int(revealed_mask_outer.sum())
        else:
            labeled_mask = select_labeled_mask(
                y_train_true,
                labeled_fraction=labeled_fraction,
                min_labeled_per_class=min_labeled_per_class,
                seed=cfg.seed + fold_idx,
            )
            n_optimization_labels_selected = int(labeled_mask.sum())
            n_validation_labels = int(len(y_val))
            n_total_labels_revealed = n_optimization_labels_selected + n_validation_labels
        y_train_masked = y_train_true.copy()
        y_train_masked[~labeled_mask] = UNLABELED_INDEX

        for row in summarize_label_mask(y_train_true, labeled_mask, dataset.label_names):
            row["fold"] = int(fold_idx)
            label_coverage_rows.append(row)

        n_outer_trainval = int(len(trainval_idx))
        label_accounting_rows.append(
            {
                "label_budget_protocol": label_budget_protocol,
                "fold": int(fold_idx),
                "target_total_label_fraction": float(labeled_fraction),
                "n_outer_trainval": n_outer_trainval,
                "n_train_cells_pre_qc": int(len(inner_train_idx)),
                "n_train_cells_post_qc": int(len(y_train_true)),
                "n_optimization_labels_selected": n_optimization_labels_selected,
                "n_optimization_labels_used": int(labeled_mask.sum()),
                "n_validation_labels": n_validation_labels,
                "n_total_labels_revealed": n_total_labels_revealed,
                "optimization_label_fraction_of_outer_trainval": float(
                    labeled_mask.sum() / n_outer_trainval
                ),
                "validation_label_fraction_of_outer_trainval": float(
                    n_validation_labels / n_outer_trainval
                ),
                "total_label_fraction_of_outer_trainval": float(
                    n_total_labels_revealed / n_outer_trainval
                ),
                "n_optimization_labels_removed_by_qc": int(
                    n_optimization_labels_selected - labeled_mask.sum()
                ),
            }
        )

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
                "label_budget_protocol": label_budget_protocol,
                "labeled_fraction_target": float(labeled_fraction),
                "labeled_fraction_actual": float(labeled_mask.mean()),
                "total_labeled_fraction_actual": float(
                    n_total_labels_revealed / n_outer_trainval
                ),
                "n_outer_trainval": n_outer_trainval,
                "n_train": int(len(y_train_true)),
                "n_labeled": int(labeled_mask.sum()),
                "n_validation_labels": n_validation_labels,
                "n_total_labels_revealed": n_total_labels_revealed,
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
    pd.DataFrame(label_accounting_rows).to_csv(out_dir / "label_budget_accounting.csv", index=False)
    if revealed_label_rows:
        pd.DataFrame(revealed_label_rows).to_csv(out_dir / "revealed_label_pool.csv", index=False)
    summary_row = limited_label_summary_row(dataset.name, model_name, effective_splits, fold_df)
    write_json(summary_row, out_dir / "cv_summary.json")
    write_json(
        {
            "dataset": dataset.name,
            "model": model_name,
            "labeled_fraction": labeled_fraction,
            "min_labeled_per_class": min_labeled_per_class,
            "label_budget_protocol": label_budget_protocol,
            "budget_validation_fraction": budget_validation_fraction,
            "label_budget_definition": (
                "optimization and validation labels share one total revealed-label budget"
                if label_budget_protocol == "strict_total"
                else "optimization-label fraction plus a separate labeled validation set"
            ),
            "n_splits": effective_splits,
            "output_dir": str(out_dir),
        },
        out_dir / "run_config.json",
    )
    return pd.DataFrame([summary_row])
