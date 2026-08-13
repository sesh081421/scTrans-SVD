#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")

from sctrans_svd.config import ExperimentConfig
from sctrans_svd.data import find_dataset_dirs
from sctrans_svd.sctrans_cv import run_sctrans_limited_label_cv
from sctrans_svd.utils import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the final scTrans-SVD limited-label cross-validation pipeline.")
    parser.add_argument("--dataset-dir", default=None, help="Run one dataset directory.")
    parser.add_argument("--data-root", default="dataset", help="Root containing dataset subdirectories.")
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="Optional dataset names to run. If omitted, all datasets under --data-root are used.",
    )
    parser.add_argument("--output-root", default="results_sctrans")
    parser.add_argument("--seeds", nargs="+", type=int, default=[4, 14, 24, 34, 44])
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.1])
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--n-top-genes", type=int, default=2000)
    parser.add_argument("--min-labeled-per-class", type=int, default=5)
    parser.add_argument(
        "--label-budget-protocol",
        choices=["strict_total", "legacy_extra_validation"],
        default="strict_total",
        help="How optimization and validation labels are counted.",
    )
    parser.add_argument(
        "--budget-validation-fraction",
        type=float,
        default=0.2,
        help="Fraction of the strict revealed-label pool reserved for validation.",
    )
    parser.add_argument("--skip-existing", action="store_true")

    parser.add_argument("--rank", type=int, default=48)
    parser.add_argument("--svd-rank", type=int, default=48)
    parser.add_argument("--sub-len", type=int, default=512)
    parser.add_argument("--gene-order", default="kmeans", choices=["none", "pca1", "kmeans"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-head", type=int, default=16)
    parser.add_argument("--n-transformer-layers", type=int, default=1)
    parser.add_argument("--dim-feedforward", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--n-epochs", type=int, default=300)
    parser.add_argument("--transformer-lr", type=float, default=3e-4)
    parser.add_argument("--transformer-weight-decay", type=float, default=1.5e-3)
    parser.add_argument("--relation-temperature", type=float, default=0.2)
    parser.add_argument("--relation-init-alpha", type=float, default=0.1)
    parser.add_argument("--reconstructed-view-source", default="mf", choices=["mf", "measured_copy"])
    parser.add_argument("--class-balance-mode", default="effective_num", choices=["none", "effective_num", "sqrt_inverse"])
    parser.add_argument("--class-balance-beta", type=float, default=0.999)
    parser.add_argument("--consistency-kl-weight", type=float, default=0.5)
    parser.add_argument("--verbose-epoch-interval", type=int, default=10)
    return parser.parse_args()


def fraction_tag(fraction: float) -> str:
    return f"frac_{fraction:.2f}".replace(".", "p")


def resolve_dataset_dirs(args: argparse.Namespace, cfg: ExperimentConfig) -> list[Path]:
    if args.dataset_dir:
        return [Path(args.dataset_dir)]
    dataset_dirs = find_dataset_dirs(args.data_root, cfg.expr_file_pattern, cfg.label_file_name)
    if args.datasets:
        by_name = {d.name: d for d in dataset_dirs}
        missing = sorted(set(args.datasets) - set(by_name))
        if missing:
            raise SystemExit(f"Requested datasets not found under {args.data_root}: {', '.join(missing)}")
        dataset_dirs = [by_name[name] for name in args.datasets]
    return dataset_dirs


def build_cfg(args: argparse.Namespace, output_root: Path, seed: int) -> ExperimentConfig:
    return ExperimentConfig(
        dataset_root=args.data_root,
        output_root=str(output_root),
        seed=int(seed),
        n_splits=int(args.n_splits),
        n_top_genes=int(args.n_top_genes),
        rank=int(args.rank),
        svd_rank=int(args.svd_rank),
        sub_len=int(args.sub_len),
        gene_order_method=args.gene_order,
        batch_size=int(args.batch_size),
        n_head=int(args.n_head),
        n_transformer_layers=int(args.n_transformer_layers),
        dim_feedforward=int(args.dim_feedforward),
        dropout=float(args.dropout),
        n_epochs=int(args.n_epochs),
        transformer_lr=float(args.transformer_lr),
        transformer_weight_decay=float(args.transformer_weight_decay),
        relation_temperature=float(args.relation_temperature),
        relation_init_alpha=float(args.relation_init_alpha),
        disable_relation=False,
        reconstructed_view_source=args.reconstructed_view_source,
        class_balance_mode=args.class_balance_mode,
        class_balance_beta=float(args.class_balance_beta),
        consistency_kl_weight=float(args.consistency_kl_weight),
        verbose_epoch_interval=int(args.verbose_epoch_interval),
    ).resolve()


def aggregate(seed_rows: list[pd.DataFrame], output_root: Path) -> None:
    if not seed_rows:
        return
    long_df = pd.concat(seed_rows, ignore_index=True)
    long_df.to_csv(output_root / "seed_scores_long.csv", index=False)
    dataset_summary = (
        long_df.groupby(["dataset", "labeled_fraction", "model"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            mean_f1=("f1_mean", "mean"),
            std_f1=("f1_mean", lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
            mean_accuracy=("accuracy_mean", "mean"),
            mean_auroc=("auroc_mean", "mean"),
        )
        .sort_values(["labeled_fraction", "dataset"])
    )
    model_summary = (
        long_df.groupby(["labeled_fraction", "model"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            n_datasets=("dataset", "nunique"),
            mean_f1=("f1_mean", "mean"),
            std_f1=("f1_mean", lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
            mean_accuracy=("accuracy_mean", "mean"),
            mean_auroc=("auroc_mean", "mean"),
        )
        .sort_values(["labeled_fraction", "mean_f1"], ascending=[True, False])
    )
    dataset_summary.to_csv(output_root / "dataset_fraction_summary.csv", index=False)
    model_summary.to_csv(output_root / "fraction_model_summary.csv", index=False)


def main() -> None:
    args = parse_args()
    output_root = ensure_dir(args.output_root)
    base_cfg = ExperimentConfig(n_splits=args.n_splits, seed=args.seeds[0], n_top_genes=args.n_top_genes).resolve()
    dataset_dirs = resolve_dataset_dirs(args, base_cfg)
    if not dataset_dirs:
        raise SystemExit("No dataset directories selected.")

    all_seed_rows: list[pd.DataFrame] = []
    for seed in args.seeds:
        for fraction in args.fractions:
            run_root = ensure_dir(output_root / f"seed_{seed}" / fraction_tag(float(fraction)) / "scTrans")
            cfg = build_cfg(args, run_root, seed)
            rows = []
            for dataset_dir in dataset_dirs:
                summary_path = run_root / dataset_dir.name / "cv_summary.json"
                if args.skip_existing and summary_path.exists():
                    rows.append(pd.DataFrame([json.loads(summary_path.read_text(encoding="utf-8"))]))
                    continue
                rows.append(
                    run_sctrans_limited_label_cv(
                        dataset_dir=dataset_dir,
                        cfg=cfg,
                        labeled_fraction=float(fraction),
                        min_labeled_per_class=int(args.min_labeled_per_class),
                        output_root=run_root,
                        model_name="scTrans",
                        label_budget_protocol=args.label_budget_protocol,
                        budget_validation_fraction=float(args.budget_validation_fraction),
                    )
                )
            if rows:
                merged = pd.concat(rows, ignore_index=True)
                merged.insert(0, "seed", int(seed))
                merged.insert(1, "labeled_fraction", float(fraction))
                merged.insert(2, "n_top_genes", int(args.n_top_genes))
                merged.to_csv(run_root / "summary.csv", index=False)
                all_seed_rows.append(merged)
    aggregate(all_seed_rows, output_root)
    print(f"Wrote scTrans results to {output_root}")


if __name__ == "__main__":
    main()
