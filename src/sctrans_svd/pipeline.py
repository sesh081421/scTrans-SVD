from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold, train_test_split

from .config import ExperimentConfig
from .data import (
    LoadedDataset,
    find_dataset_dirs,
    fit_train_preprocessor,
    load_dataset,
    subset_dataset,
    transform_eval_split,
)
from .factorization import (
    infer_cell_factors_closed_form,
    optimize_matrix_factorization,
    svd_embedding,
)
from .model import (
    build_chunk_relation_matrix,
    compute_gene_order_from_factors,
    evaluate_dual_view,
    make_subvectors_with_mapping,
    train_one_model,
)
from .utils import ensure_dir, get_safe_stratify_labels, set_seed, to_dense_numpy, write_json


def build_dualview_dataloader(reconstructed_x, measured_x, labels, batch_size: int = 64, shuffle: bool = False):
    dataset = TensorDataset(
        torch.tensor(reconstructed_x, dtype=torch.float32),
        torch.tensor(measured_x, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.long),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _encode_labels_with_mapping(labels_series: pd.Series, label_names: list[str]) -> np.ndarray:
    cat = pd.Categorical(labels_series.astype(str), categories=label_names)
    codes = cat.codes.astype(np.int64)
    if np.any(codes < 0):
        unknown = sorted(set(labels_series.astype(str)) - set(label_names))
        raise ValueError(f"Encountered labels outside mapping: {unknown}")
    return codes




def _effective_n_splits(y: np.ndarray, requested: int) -> int:
    y = np.asarray(y).reshape(-1)
    _, counts = np.unique(y, return_counts=True)
    min_count = int(np.min(counts)) if counts.size else 0
    if min_count < 2:
        raise ValueError(
            f"At least one class has fewer than 2 samples (min_count={min_count}); stratified CV is not possible."
        )
    return max(2, min(requested, min_count))


def prepare_split_artifacts(
    train_split: LoadedDataset,
    eval_split: LoadedDataset,
    cfg: ExperimentConfig,
    device: torch.device,
    prefit: dict | None = None,
):
    reconstructed_view_source = str(cfg.reconstructed_view_source).lower()
    if prefit is None:
        train_adata, selected_genes = fit_train_preprocessor(train_split, cfg)
        M_train = to_dense_numpy(train_adata.X)
        A_init, B_init = svd_embedding(M_train, cfg.svd_rank, device=device)
        U_train, V, reconstructed_train = optimize_matrix_factorization(M_train, A_init, B_init, cfg, device=device)
        gene_factors = V.T
        gene_order = compute_gene_order_from_factors(
            gene_factors=gene_factors,
            sub_len=cfg.sub_len,
            method=cfg.gene_order_method,
            n_clusters=cfg.gene_order_kmeans_clusters,
            row_normalize=cfg.gene_order_row_normalize,
            random_state=cfg.seed,
        )

        train_measured_ordered = M_train[:, gene_order]
        if reconstructed_view_source == "measured_copy":
            train_reconstructed_ordered = train_measured_ordered.copy()
        else:
            train_reconstructed_ordered = reconstructed_train[:, gene_order]
        gene_factors_ord = gene_factors[gene_order]
        train_reconstructed, sub_to_gene_map = make_subvectors_with_mapping(train_reconstructed_ordered, cfg.sub_len)
        train_measured, _ = make_subvectors_with_mapping(train_measured_ordered, cfg.sub_len)
        relation_matrix = build_chunk_relation_matrix(
            gene_factors=gene_factors_ord,
            sub_to_gene_map=sub_to_gene_map,
            temperature=cfg.relation_temperature,
        )
        if cfg.disable_relation:
            relation_matrix = np.zeros_like(relation_matrix, dtype=np.float32)

        prefit = {
            "selected_genes": selected_genes,
            "V": V,
            "gene_order": gene_order,
            "relation_matrix": relation_matrix,
            "train_gene_names_ordered": np.asarray(selected_genes)[gene_order].tolist(),
            "gene_factors_ord": gene_factors_ord,
            "chunk_gene_factors": np.stack(
                [
                    gene_factors_ord[gene_indices].mean(axis=0) if len(gene_indices) > 0
                    else np.zeros((gene_factors_ord.shape[1],), dtype=np.float32)
                    for gene_indices in sub_to_gene_map
                ],
                axis=0,
            ).astype(np.float32),
        }
    else:
        train_adata = None
        train_measured = None
        train_reconstructed = None
        U_train = None

    eval_adata = transform_eval_split(eval_split, prefit["selected_genes"], cfg)
    M_eval = to_dense_numpy(eval_adata.X)
    U_eval, reconstructed_eval = infer_cell_factors_closed_form(M_eval, prefit["V"], ridge=cfg.ridge_inference)
    gene_order = np.asarray(prefit["gene_order"], dtype=int)
    eval_measured_ordered = M_eval[:, gene_order]
    if reconstructed_view_source == "measured_copy":
        eval_reconstructed_ordered = eval_measured_ordered.copy()
    else:
        eval_reconstructed_ordered = reconstructed_eval[:, gene_order]
    eval_measured, _ = make_subvectors_with_mapping(eval_measured_ordered, cfg.sub_len)
    eval_reconstructed, _ = make_subvectors_with_mapping(eval_reconstructed_ordered, cfg.sub_len)

    if train_adata is not None:
        return {
            "prefit": prefit,
            "train_adata": train_adata,
            "train_measured": train_measured,
            "train_reconstructed": train_reconstructed,
            "train_cell_factors": U_train,
            "train_cell_ids": train_adata.obs_names.to_numpy(),
            "train_labels": train_adata.obs["cell_type"].astype(str).values,
            "eval_adata": eval_adata,
            "eval_measured": eval_measured,
            "eval_reconstructed": eval_reconstructed,
            "eval_cell_factors": U_eval,
            "eval_cell_ids": eval_adata.obs_names.to_numpy(),
            "eval_labels": eval_adata.obs["cell_type"].astype(str).values,
        }

    return {
        "prefit": prefit,
        "eval_adata": eval_adata,
        "eval_measured": eval_measured,
        "eval_reconstructed": eval_reconstructed,
        "eval_cell_factors": U_eval,
        "eval_cell_ids": eval_adata.obs_names.to_numpy(),
        "eval_labels": eval_adata.obs["cell_type"].astype(str).values,
    }


def _save_fold_probability_frame(
    output_dir: Path,
    fold_idx: int,
    cell_ids: np.ndarray,
    true_ids: np.ndarray,
    pred_ids: np.ndarray,
    probs: np.ndarray,
    label_names: list[str],
) -> None:
    roc_dir = ensure_dir(output_dir / "roc_data")
    probs_df = pd.DataFrame(probs, columns=[f"prob_class_{i}" for i in range(probs.shape[1])])
    probs_df.insert(0, "cell_id", cell_ids)
    probs_df["true_label"] = true_ids
    probs_df["pred_label"] = pred_ids
    probs_df["true_label_name"] = [label_names[i] for i in true_ids]
    probs_df["pred_label_name"] = [label_names[i] for i in pred_ids]
    probs_df.to_csv(roc_dir / f"fold{fold_idx}.csv", index=False)


def run_dataset_cv(dataset_dir: str | Path, cfg: ExperimentConfig) -> dict:
    cfg = cfg.resolve()
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = load_dataset(dataset_dir, cfg)
    out_dir = ensure_dir(Path(cfg.output_root) / dataset.name)
    print(f"\n[DATASET] {dataset.name}")
    print(f"  raw shape={dataset.expression.shape}, classes={len(dataset.label_names)}")

    write_json(cfg.to_dict(), out_dir / "config.json")
    pd.DataFrame({"class_id": range(len(dataset.label_names)), "class_name": dataset.label_names}).to_csv(
        out_dir / "label_mapping.csv", index=False
    )
    pd.DataFrame({
        "cell_id": dataset.cell_ids,
        "true_label_id": dataset.encoded_labels,
        "true_label": dataset.labels.values,
    }).to_csv(out_dir / "cell_metadata.csv", index=False)

    effective_splits = _effective_n_splits(dataset.encoded_labels, cfg.n_splits)
    if effective_splits != cfg.n_splits:
        print(
            f"  [INFO] Reducing n_splits from {cfg.n_splits} to {effective_splits} "
            f"because the rarest class has only {effective_splits} samples."
        )
    skf = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=cfg.seed)
    fold_metrics = []

    for fold_idx, (trainval_idx, test_idx) in enumerate(skf.split(dataset.expression, dataset.encoded_labels), start=1):
        print(f"  [Fold {fold_idx}/{effective_splits}]")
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
        val_bundle = train_bundle
        test_bundle = prepare_split_artifacts(train_split, test_split, cfg, device=device, prefit=prefit)

        y_train = _encode_labels_with_mapping(pd.Series(train_bundle["train_labels"]), dataset.label_names)
        y_val = _encode_labels_with_mapping(pd.Series(val_bundle["eval_labels"]), dataset.label_names)
        y_test = _encode_labels_with_mapping(pd.Series(test_bundle["eval_labels"]), dataset.label_names)

        train_loader = build_dualview_dataloader(
            train_bundle["train_reconstructed"],
            train_bundle["train_measured"],
            y_train,
            batch_size=cfg.batch_size,
            shuffle=True,
        )
        val_loader = build_dualview_dataloader(
            val_bundle["eval_reconstructed"],
            val_bundle["eval_measured"],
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
        )

        test_metrics = evaluate_dual_view(
            model,
            test_loader,
            relation_matrix,
            num_classes=len(dataset.label_names),
            cfg=cfg,
            device=device,
        )

        _save_fold_probability_frame(
            output_dir=out_dir,
            fold_idx=fold_idx,
            cell_ids=test_bundle["eval_cell_ids"],
            true_ids=y_test,
            pred_ids=test_metrics["preds"],
            probs=test_metrics["probs"],
            label_names=dataset.label_names,
        )

        fold_metrics.append(
            {
                "fold": fold_idx,
                "n_train_cells": int(len(y_train)),
                "n_val_cells": int(len(y_val)),
                "n_test_cells": int(len(y_test)),
                "accuracy": float(test_metrics["accuracy"]),
                "precision": float(test_metrics["precision"]),
                "recall": float(test_metrics["recall"]),
                "f1": float(test_metrics["f1"]),
                "auroc": float(test_metrics["auroc"]),
            }
        )
        print(
            f"    Test: acc={test_metrics['accuracy']:.4f} "
            f"macro_f1={test_metrics['f1']:.4f} auroc={test_metrics['auroc']:.4f}"
        )

    fold_metrics_df = pd.DataFrame(fold_metrics)
    fold_metrics_df.to_csv(out_dir / "fold_metrics.csv", index=False)

    summary = {
        "dataset": dataset.name,
        "n_cells": int(dataset.expression.shape[0]),
        "n_genes": int(dataset.expression.shape[1]),
        "n_classes": int(len(dataset.label_names)),
        "accuracy_mean": float(fold_metrics_df["accuracy"].mean()),
        "accuracy_std": float(fold_metrics_df["accuracy"].std(ddof=1) if len(fold_metrics_df) > 1 else 0.0),
        "precision_mean": float(fold_metrics_df["precision"].mean()),
        "recall_mean": float(fold_metrics_df["recall"].mean()),
        "f1_mean": float(fold_metrics_df["f1"].mean()),
        "f1_std": float(fold_metrics_df["f1"].std(ddof=1) if len(fold_metrics_df) > 1 else 0.0),
        "auroc_mean": float(fold_metrics_df["auroc"].mean()),
        "auroc_std": float(fold_metrics_df["auroc"].std(ddof=1) if len(fold_metrics_df) > 1 else 0.0),
    }
    write_json(summary, out_dir / "cv_summary.json")
    print(
        f"  [Summary] acc={summary['accuracy_mean']:.4f}±{summary['accuracy_std']:.4f} | "
        f"macro_f1={summary['f1_mean']:.4f}±{summary['f1_std']:.4f} | "
        f"auroc={summary['auroc_mean']:.4f}±{summary['auroc_std']:.4f}"
    )

    print("  [Full-data model] training artifact model for visualization outputs...")
    train_full_model_and_save_outputs(dataset, out_dir, cfg, device=device)

    result_row = {
        "dataset_name": dataset.name,
        "dualview_accuracy": summary["accuracy_mean"],
        "dualview_accuracy_std": summary["accuracy_std"],
        "dualview_precision": summary["precision_mean"],
        "dualview_recall": summary["recall_mean"],
        "dualview_f1": summary["f1_mean"],
        "dualview_f1_std": summary["f1_std"],
        "dualview_auroc": summary["auroc_mean"],
        "dualview_auroc_std": summary["auroc_std"],
    }
    return result_row


def train_full_model_and_save_outputs(dataset: LoadedDataset, out_dir: Path, cfg: ExperimentConfig, device: torch.device) -> None:
    full_idx = np.arange(len(dataset.encoded_labels))
    stratify_target = get_safe_stratify_labels(dataset.encoded_labels)
    train_idx, val_idx = train_test_split(
        full_idx,
        test_size=cfg.val_split_ratio,
        random_state=cfg.seed,
        stratify=stratify_target,
    )
    train_split = subset_dataset(dataset, train_idx)
    val_split = subset_dataset(dataset, val_idx)

    train_bundle = prepare_split_artifacts(train_split, val_split, cfg, device=device, prefit=None)
    prefit = train_bundle["prefit"]
    all_bundle = prepare_split_artifacts(train_split, dataset, cfg, device=device, prefit=prefit)

    y_train = _encode_labels_with_mapping(pd.Series(train_bundle["train_labels"]), dataset.label_names)
    y_val = _encode_labels_with_mapping(pd.Series(train_bundle["eval_labels"]), dataset.label_names)
    y_all = _encode_labels_with_mapping(pd.Series(all_bundle["eval_labels"]), dataset.label_names)

    train_loader = build_dualview_dataloader(
        train_bundle["train_reconstructed"], train_bundle["train_measured"], y_train,
        batch_size=cfg.batch_size, shuffle=True,
    )
    val_loader = build_dualview_dataloader(
        train_bundle["eval_reconstructed"], train_bundle["eval_measured"], y_val,
        batch_size=cfg.batch_size, shuffle=False,
    )
    all_loader = build_dualview_dataloader(
        all_bundle["eval_reconstructed"], all_bundle["eval_measured"], y_all,
        batch_size=cfg.batch_size, shuffle=False,
    )

    relation_matrix = torch.tensor(prefit["relation_matrix"], dtype=torch.float32, device=device)
    model = train_one_model(
        train_loader=train_loader,
        val_loader=val_loader,
        relation_matrix=relation_matrix,
        num_classes=len(dataset.label_names),
        cfg=cfg,
        device=device,
    )
    torch.save(model.state_dict(), out_dir / "scTrans_dualview_relation.pt")
    pd.DataFrame(prefit["relation_matrix"]).to_csv(out_dir / "chunk_relation_matrix.csv", index=False)
    pd.DataFrame({
        "new_pos": np.arange(len(prefit["gene_order"])),
        "gene_name": np.asarray(prefit["selected_genes"])[prefit["gene_order"]],
        "old_pos": prefit["gene_order"],
    }).to_csv(out_dir / "gene_order.csv", index=False)

    inference = evaluate_dual_view(
        model,
        all_loader,
        relation_matrix,
        num_classes=len(dataset.label_names),
        cfg=cfg,
        device=device,
    )
    pred_indices = inference["preds"]
    pred_labels = [dataset.label_names[i] for i in pred_indices]
    max_prob = inference["probs"].max(axis=1)
    pd.DataFrame({
        "cell_id": all_bundle["eval_cell_ids"],
        "true_label_id": y_all,
        "true_label": all_bundle["eval_labels"],
        "pred_label_id": pred_indices,
        "predicted_label": pred_labels,
        "max_prob": max_prob,
    }).to_csv(out_dir / "predicted_labels_dualview.csv", index=False)

    act_df = pd.DataFrame(inference["reprs"])
    act_df.insert(0, "cell_id", all_bundle["eval_cell_ids"])
    act_df.insert(1, "true_label", all_bundle["eval_labels"])
    act_df["predicted_label"] = pred_labels
    act_df.to_csv(out_dir / "umap_activations_dualview.csv", index=False)


def _load_existing_result_row(output_root: str | Path, dataset_name: str) -> dict | None:
    out_dir = Path(output_root) / dataset_name
    summary_path = out_dir / "cv_summary.json"
    if not summary_path.exists():
        return None
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    required = [
        "accuracy_mean",
        "accuracy_std",
        "precision_mean",
        "recall_mean",
        "f1_mean",
        "f1_std",
        "auroc_mean",
        "auroc_std",
    ]
    if not all(k in summary for k in required):
        return None
    return {
        "dataset_name": dataset_name,
        "dualview_accuracy": float(summary["accuracy_mean"]),
        "dualview_accuracy_std": float(summary["accuracy_std"]),
        "dualview_precision": float(summary["precision_mean"]),
        "dualview_recall": float(summary["recall_mean"]),
        "dualview_f1": float(summary["f1_mean"]),
        "dualview_f1_std": float(summary["f1_std"]),
        "dualview_auroc": float(summary["auroc_mean"]),
        "dualview_auroc_std": float(summary["auroc_std"]),
    }


def run_all_datasets(
    dataset_root: str,
    cfg: ExperimentConfig,
    selected_datasets: list[str] | None = None,
    skip_existing: bool = False,
) -> pd.DataFrame:
    dataset_dirs = find_dataset_dirs(dataset_root, cfg.expr_file_pattern, cfg.label_file_name)
    if selected_datasets is not None:
        selected = set(selected_datasets)
        dataset_dirs = [d for d in dataset_dirs if d.name in selected]
    rows = []
    for dataset_dir in dataset_dirs:
        if skip_existing:
            existing_row = _load_existing_result_row(cfg.output_root, dataset_dir.name)
            if existing_row is not None:
                print(f"[SKIP] {dataset_dir.name} already exists at {Path(cfg.output_root) / dataset_dir.name}")
                rows.append(existing_row)
                continue
        rows.append(run_dataset_cv(dataset_dir, cfg))
    results_df = pd.DataFrame(rows)
    if not results_df.empty:
        results_df.to_csv(cfg.final_results_csv, index=False)
    return results_df
