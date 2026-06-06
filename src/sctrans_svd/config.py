from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Any


@dataclass
class ExperimentConfig:
    seed: int = 42

    # Data / preprocessing
    dataset_root: str = "/workspace/volume/scTrans_dualview/dataset"
    expr_file_pattern: str = "*_data.csv"
    label_file_name: str = "labels.csv"
    label_column: str = "cell_id"   # legacy datasets store label strings under this column name
    mt_prefix: str = "MT-"
    mt_pct_max: float = 10.0
    n_top_genes: int = 2000
    normalize_target_sum: float = 1e4

    # MF / SVD
    svd_rank: int = 48
    rank: int = 48
    pseudo_huber_delta: float = 0.5
    num_epochs_svd: int = 500
    learning_rate_svd: float = 1.4e-4
    weight_decay_svd: float = 2.7e-4
    early_stopping_patience_svd: int = 30
    ridge_inference: float = 1e-4

    # Chunking / ordering / relation
    sub_len: int = 512
    gene_order_method: str = "kmeans"   # none / pca1 / kmeans
    gene_order_kmeans_clusters: int | None = None
    gene_order_row_normalize: bool = True
    relation_temperature: float = 0.2
    relation_init_alpha: float = 0.1
    disable_relation: bool = False
    reconstructed_view_source: str = "mf"  # mf / measured_copy
    branch_mode: str = "dual"  # dual / expression_only / reconstructed_only

    # Transformer
    batch_size: int = 64
    d_model: int | None = None
    n_head: int = 16
    n_transformer_layers: int = 1
    dim_feedforward: int = 1024
    dropout: float = 0.1
    n_epochs: int = 300
    transformer_lr: float = 3e-4
    transformer_weight_decay: float = 1.5e-3
    transformer_early_stopping_patience: int = 30
    transformer_disable_early_stopping: bool = False
    train_sampler_mode: str = "none"
    classifier_loss: str = "ce"
    classifier_head: str = "linear"
    arcface_scale: float = 24.0
    arcface_margin: float = 0.2
    focal_gamma: float = 2.0
    label_smoothing: float = 0.0
    supcon_weight: float = 0.0
    supcon_temperature: float = 0.1
    aux_expr_ce_weight: float = 0.0
    aux_latent_ce_weight: float = 0.0
    repr_align_weight: float = 0.0
    branch_feature_dropout: float = 0.0
    grad_clip_norm: float = 1.0
    scheduler_factor: float = 0.5
    scheduler_patience: int = 8
    scheduler_min_lr: float = 1e-5
    latent_branch_init_alpha: float = 0.35
    gene_prior_init_alpha: float = 0.12
    val_split_ratio: float = 0.2
    n_splits: int = 5

    # Simplified dual-view objective: CE(fused_logits, y) + lambda * symmetric_KL(reconstructed, expression)
    class_balance_mode: str = "effective_num"  # none / effective_num / sqrt_inverse
    class_balance_beta: float = 0.999
    consistency_kl_weight: float = 0.5
    consistency_temperature: float = 1.0

    # Logging / output
    verbose_epoch_interval: int = 10
    log_loss_components: bool = False
    output_root: str = "results_dualview"
    final_results_csv: str = "final_results_dualview_relation.csv"

    def resolve(self) -> "ExperimentConfig":
        if self.sub_len <= 0:
            raise ValueError(f"sub_len must be positive, got {self.sub_len}")
        if self.d_model is None:
            self.d_model = self.sub_len
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.n_head <= 0:
            raise ValueError(f"n_head must be positive, got {self.n_head}")
        if self.n_transformer_layers <= 0:
            raise ValueError(
                f"n_transformer_layers must be positive, got {self.n_transformer_layers}"
            )
        if str(self.train_sampler_mode).lower() not in {"none", "off", "disabled", "inverse", "sqrt_inverse", "sqrt-inverse", "sqrt"}:
            raise ValueError(f"Unsupported train_sampler_mode: {self.train_sampler_mode}")
        if str(self.reconstructed_view_source).lower() not in {"mf", "measured_copy"}:
            raise ValueError(f"Unsupported reconstructed_view_source: {self.reconstructed_view_source}")
        if str(self.branch_mode).lower() not in {"dual", "expression_only", "reconstructed_only"}:
            raise ValueError(f"Unsupported branch_mode: {self.branch_mode}")
        if str(self.classifier_loss).lower() not in {"ce", "cross_entropy", "focal"}:
            raise ValueError(f"Unsupported classifier_loss: {self.classifier_loss}")
        if str(self.classifier_head).lower() not in {"linear", "arcface"}:
            raise ValueError(f"Unsupported classifier_head: {self.classifier_head}")
        if self.arcface_scale <= 0:
            raise ValueError(f"arcface_scale must be positive, got {self.arcface_scale}")
        if self.arcface_margin < 0:
            raise ValueError(f"arcface_margin must be non-negative, got {self.arcface_margin}")
        if self.focal_gamma < 0:
            raise ValueError(f"focal_gamma must be non-negative, got {self.focal_gamma}")
        if not 0.0 <= self.label_smoothing < 1.0:
            raise ValueError(f"label_smoothing must be in [0, 1), got {self.label_smoothing}")
        if self.supcon_weight < 0:
            raise ValueError(f"supcon_weight must be non-negative, got {self.supcon_weight}")
        if self.supcon_temperature <= 0:
            raise ValueError(
                f"supcon_temperature must be positive, got {self.supcon_temperature}"
            )
        if self.aux_expr_ce_weight < 0:
            raise ValueError(
                f"aux_expr_ce_weight must be non-negative, got {self.aux_expr_ce_weight}"
            )
        if self.aux_latent_ce_weight < 0:
            raise ValueError(
                f"aux_latent_ce_weight must be non-negative, got {self.aux_latent_ce_weight}"
            )
        if self.repr_align_weight < 0:
            raise ValueError(
                f"repr_align_weight must be non-negative, got {self.repr_align_weight}"
            )
        if self.branch_feature_dropout < 0:
            raise ValueError(
                f"branch_feature_dropout must be non-negative, got {self.branch_feature_dropout}"
            )
        if self.grad_clip_norm < 0:
            raise ValueError(f"grad_clip_norm must be non-negative, got {self.grad_clip_norm}")
        if not 0.0 < self.scheduler_factor <= 1.0:
            raise ValueError(f"scheduler_factor must be in (0, 1], got {self.scheduler_factor}")
        if self.scheduler_patience < 0:
            raise ValueError(f"scheduler_patience must be non-negative, got {self.scheduler_patience}")
        if self.scheduler_min_lr < 0:
            raise ValueError(f"scheduler_min_lr must be non-negative, got {self.scheduler_min_lr}")
        if not 0.0 < self.latent_branch_init_alpha < 1.0:
            raise ValueError(
                f"latent_branch_init_alpha must be in (0, 1), got {self.latent_branch_init_alpha}"
            )
        if not 0.0 < self.gene_prior_init_alpha < 1.0:
            raise ValueError(
                f"gene_prior_init_alpha must be in (0, 1), got {self.gene_prior_init_alpha}"
            )
        if str(self.class_balance_mode).lower() not in {"none", "off", "disabled", "effective_num", "sqrt_inverse", "sqrt-inverse", "sqrt"}:
            raise ValueError(f"Unsupported class_balance_mode: {self.class_balance_mode}")
        if not 0.0 < self.class_balance_beta < 1.0:
            raise ValueError(f"class_balance_beta must be in (0, 1), got {self.class_balance_beta}")
        if self.d_model % self.n_head != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_head ({self.n_head})"
            )
        if self.n_splits < 2:
            raise ValueError(f"n_splits must be at least 2, got {self.n_splits}")
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
