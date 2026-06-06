from __future__ import annotations

import copy
import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

from .config import ExperimentConfig


def compute_gene_order_from_factors(
    gene_factors: np.ndarray,
    sub_len: int,
    method: str = "none",
    n_clusters: int | None = None,
    row_normalize: bool = True,
    random_state: int = 42,
) -> np.ndarray:
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans

    gf = np.asarray(gene_factors, dtype=np.float32)
    if gf.ndim != 2 or gf.shape[0] == 0:
        return np.arange(gf.shape[0], dtype=int)

    gf = gf - gf.mean(axis=0, keepdims=True)
    if row_normalize:
        gf = gf / (np.linalg.norm(gf, axis=1, keepdims=True) + 1e-8)

    method = str(method).lower()
    if method in ["none", "identity", "orig", "original"]:
        return np.arange(gf.shape[0], dtype=int)

    if method in ["pca1", "pca", "pc1"]:
        pca = PCA(n_components=1, random_state=random_state)
        score = pca.fit_transform(gf).ravel()
        return np.argsort(score).astype(int)

    if method in ["kmeans", "km"]:
        n_genes = gf.shape[0]
        n_chunks = int(math.ceil(n_genes / float(sub_len)))
        if n_clusters is None:
            n_clusters = max(2, min(n_genes, n_chunks * 4))
        n_clusters = int(max(2, min(n_clusters, n_genes)))
        km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        cluster_id = km.fit_predict(gf)
        pca = PCA(n_components=1, random_state=random_state)
        gene_score = pca.fit_transform(gf).ravel()
        centroid_score = pca.transform(km.cluster_centers_).ravel()
        cluster_order = np.argsort(centroid_score)
        order = []
        for c in cluster_order:
            idx = np.where(cluster_id == c)[0]
            idx = idx[np.argsort(gene_score[idx])]
            order.extend(idx.tolist())
        return np.asarray(order, dtype=int)

    raise ValueError(f"Unknown gene_order_method={method}")


def make_subvectors_with_mapping(X: np.ndarray, sub_len: int) -> tuple[np.ndarray, list[list[int]]]:
    X = np.asarray(X, dtype=np.float32)
    n_cells, n_genes = X.shape
    n_chunks = int(math.ceil(n_genes / sub_len))
    subvectors = np.zeros((n_cells, n_chunks, sub_len), dtype=np.float32)
    sub_to_gene_map: list[list[int]] = []

    for chunk_idx in range(n_chunks):
        start = chunk_idx * sub_len
        end = min(start + sub_len, n_genes)
        subvectors[:, chunk_idx, : end - start] = X[:, start:end]
        sub_to_gene_map.append(list(range(start, end)))

    return subvectors, sub_to_gene_map


def build_chunk_relation_matrix(gene_factors: np.ndarray, sub_to_gene_map: list[list[int]], temperature: float = 0.2) -> np.ndarray:
    gene_factors = np.asarray(gene_factors, dtype=np.float32)
    num_chunks = len(sub_to_gene_map)
    if num_chunks == 0:
        return np.zeros((0, 0), dtype=np.float32)
    if num_chunks == 1:
        return np.zeros((1, 1), dtype=np.float32)

    chunk_embeddings = []
    for gene_indices in sub_to_gene_map:
        if len(gene_indices) == 0:
            chunk_embeddings.append(np.zeros((gene_factors.shape[1],), dtype=np.float32))
        else:
            chunk_embeddings.append(gene_factors[gene_indices].mean(axis=0))
    chunk_embeddings = np.stack(chunk_embeddings, axis=0)
    chunk_embeddings = chunk_embeddings / (np.linalg.norm(chunk_embeddings, axis=1, keepdims=True) + 1e-8)

    similarity = np.matmul(chunk_embeddings, chunk_embeddings.T)
    np.fill_diagonal(similarity, -1e9)
    similarity = similarity / max(temperature, 1e-6)
    similarity = similarity - similarity.max(axis=1, keepdims=True)
    relation = np.exp(similarity)
    np.fill_diagonal(relation, 0.0)
    row_sums = relation.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    relation = relation / row_sums
    return relation.astype(np.float32)


class ChunkRelationMixer(nn.Module):
    def __init__(self, init_alpha: float):
        super().__init__()
        init_alpha = float(np.clip(init_alpha, 1e-4, 1 - 1e-4))
        self.alpha_logit = nn.Parameter(torch.logit(torch.tensor(init_alpha, dtype=torch.float32)))

    def forward(self, src: torch.Tensor, relation_matrix: Optional[torch.Tensor] = None) -> torch.Tensor:
        if relation_matrix is None:
            return src
        alpha = torch.sigmoid(self.alpha_logit)
        relation_matrix = relation_matrix.to(src.device, dtype=src.dtype)
        related_src = torch.einsum("ij,jbd->ibd", relation_matrix, src)
        return src + alpha * related_src


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float, relation_init_alpha: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.activation = nn.GELU()
        self.relation_mixer = ChunkRelationMixer(init_alpha=relation_init_alpha)

    def forward(self, src: torch.Tensor, relation_matrix: Optional[torch.Tensor] = None):
        src = self.relation_mixer(src, relation_matrix=relation_matrix)
        src2, attn_weights = self.self_attn(src, src, src)
        src = self.norm1(src + self.dropout(src2))
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = self.norm2(src + self.dropout(src2))
        return src, attn_weights


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-(math.log(10000.0) / d_model)))
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div_term)
        else:
            pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[: x.size(0), : x.size(1), :]
        return self.dropout(x)


class scTransDualView(nn.Module):
    def __init__(self, cfg: ExperimentConfig, num_classes: int):
        super().__init__()
        d_model = cfg.d_model or cfg.sub_len
        self.branch_mode = str(cfg.branch_mode).lower()
        self.encoder_layers = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    d_model=d_model,
                    dim_feedforward=cfg.dim_feedforward,
                    nhead=cfg.n_head,
                    dropout=cfg.dropout,
                    relation_init_alpha=cfg.relation_init_alpha,
                )
                for _ in range(cfg.n_transformer_layers)
            ]
        )
        self.positional_encoding = PositionalEncoding(d_model=d_model, dropout=cfg.dropout)
        self.pred_layer = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, num_classes),
        )

    def encode(self, x: torch.Tensor, relation_matrix: Optional[torch.Tensor] = None):
        x = x.permute(1, 0, 2)
        x = self.positional_encoding(x)
        attn = None
        for encoder_layer in self.encoder_layers:
            x, attn = encoder_layer(x, relation_matrix=relation_matrix)
        x = x.transpose(0, 1)
        pooled = x.mean(dim=1)
        return pooled, attn

    def classify(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.pred_layer(pooled)

    def forward_dual_view(self, reconstructed_x: torch.Tensor, measured_x: torch.Tensor, relation_matrix: Optional[torch.Tensor] = None):
        reconstructed_repr, reconstructed_attn = self.encode(reconstructed_x, relation_matrix=relation_matrix)
        measured_repr, measured_attn = self.encode(measured_x, relation_matrix=relation_matrix)
        reconstructed_logits = self.classify(reconstructed_repr)
        measured_logits = self.classify(measured_repr)
        if self.branch_mode == "reconstructed_only":
            fused_logits = reconstructed_logits
            fused_repr = reconstructed_repr
        elif self.branch_mode == "expression_only":
            fused_logits = measured_logits
            fused_repr = measured_repr
        else:
            fused_logits = 0.5 * (reconstructed_logits + measured_logits)
            fused_repr = 0.5 * (reconstructed_repr + measured_repr)
        return {
            "reconstructed_logits": reconstructed_logits,
            "measured_logits": measured_logits,
            "fused_logits": fused_logits,
            "reconstructed_repr": reconstructed_repr,
            "measured_repr": measured_repr,
            "fused_repr": fused_repr,
            "reconstructed_attn": reconstructed_attn,
            "measured_attn": measured_attn,
        }


def symmetric_kl_with_logits(logits_a: torch.Tensor, logits_b: torch.Tensor, temperature: float) -> torch.Tensor:
    log_pa = F.log_softmax(logits_a / temperature, dim=1)
    log_pb = F.log_softmax(logits_b / temperature, dim=1)
    pa = log_pa.exp()
    pb = log_pb.exp()
    kl_ab = F.kl_div(log_pa, pb, reduction="batchmean")
    kl_ba = F.kl_div(log_pb, pa, reduction="batchmean")
    return 0.5 * (kl_ab + kl_ba) * (temperature ** 2)


def compute_class_balance_weights(
    labels: torch.Tensor | np.ndarray,
    num_classes: int,
    cfg: ExperimentConfig,
) -> torch.Tensor | None:
    mode = str(cfg.class_balance_mode).lower()
    if mode in {"none", "off", "disabled"}:
        return None

    if isinstance(labels, torch.Tensor):
        labels_np = labels.detach().cpu().numpy()
    else:
        labels_np = np.asarray(labels)
    labels_np = labels_np.reshape(-1)
    valid = labels_np[labels_np >= 0]
    if valid.size == 0:
        return None

    counts = np.bincount(valid.astype(np.int64), minlength=num_classes).astype(np.float64)
    weights = np.zeros(num_classes, dtype=np.float64)
    present = counts > 0
    if not np.any(present):
        return None

    if mode == "effective_num":
        beta = float(cfg.class_balance_beta)
        effective_num = 1.0 - np.power(beta, counts[present])
        weights[present] = (1.0 - beta) / np.maximum(effective_num, 1e-12)
    elif mode in {"sqrt_inverse", "sqrt-inverse", "sqrt"}:
        weights[present] = 1.0 / np.sqrt(counts[present])
    else:
        raise ValueError(f"Unsupported class_balance_mode: {cfg.class_balance_mode}")

    weights[present] = weights[present] / np.mean(weights[present])
    return torch.tensor(weights, dtype=torch.float32)


def dual_view_loss(
    outputs: dict,
    labels: torch.Tensor,
    cfg: ExperimentConfig,
    class_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    """Simplified dual-view objective: supervised fused CE plus branch consistency."""
    ignore_index = -100
    valid_mask = labels != ignore_index
    zero = outputs["fused_logits"].new_zeros(())
    weight_tensor = None
    if class_weights is not None:
        weight_tensor = class_weights.to(outputs["fused_logits"].device, dtype=outputs["fused_logits"].dtype)

    if bool(valid_mask.any()):
        ce_fused = F.cross_entropy(outputs["fused_logits"], labels, ignore_index=ignore_index, weight=weight_tensor)
    else:
        ce_fused = zero
    consistency_kl = symmetric_kl_with_logits(
        outputs["reconstructed_logits"], outputs["measured_logits"], cfg.consistency_temperature
    )
    total_loss = ce_fused + cfg.consistency_kl_weight * consistency_kl
    return total_loss, {
        "ce_fused": float(ce_fused.detach().cpu()),
        "consistency_kl": float(consistency_kl.detach().cpu()),
        "total": float(total_loss.detach().cpu()),
    }


def safe_multiclass_auroc(y_true: np.ndarray, probs: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    if probs.ndim != 2 or probs.size == 0:
        return float("nan")
    n_classes = probs.shape[1]
    counts = np.bincount(y_true, minlength=n_classes)
    available = np.where(counts > 0)[0]
    if len(available) <= 1:
        return float("nan")
    y_true_onehot = np.eye(n_classes)[y_true][:, available]
    try:
        return float(
            roc_auc_score(
                y_true_onehot,
                probs[:, available],
                average="macro",
                multi_class="ovr",
                labels=available,
            )
        )
    except Exception:
        return float("nan")


def _update_component_sums(component_sums: dict[str, float], batch_terms: dict[str, float], batch_size: int) -> None:
    for key, value in batch_terms.items():
        component_sums[key] = component_sums.get(key, 0.0) + (float(value) * int(batch_size))


def _average_component_sums(component_sums: dict[str, float], total_count: int) -> dict[str, float]:
    denom = max(int(total_count), 1)
    return {key: float(value) / denom for key, value in component_sums.items()}


def _format_component_line(component_means: dict[str, float]) -> str:
    ordered = [
        ("fused_ce", "fused_ce"),
        ("view_kl", "view_kl"),
        ("total", "total"),
    ]
    parts = [f"{label}={component_means.get(key, 0.0):.4f}" for key, label in ordered]
    return " | ".join(parts)


def evaluate_dual_view(model: scTransDualView, dataloader, relation_matrix: torch.Tensor, num_classes: int, cfg: ExperimentConfig, device: torch.device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    preds, labels, probs_all, reprs_all = [], [], [], []

    with torch.no_grad():
        for batch_reconstructed, batch_measured, batch_labels in dataloader:
            batch_reconstructed = batch_reconstructed.to(device)
            batch_measured = batch_measured.to(device)
            batch_labels = batch_labels.to(device)

            outputs = model.forward_dual_view(batch_reconstructed, batch_measured, relation_matrix=relation_matrix)
            loss, _ = dual_view_loss(outputs, batch_labels, cfg)
            fused_logits = outputs["fused_logits"]
            probs = F.softmax(fused_logits, dim=1)
            pred = fused_logits.argmax(dim=1)

            total_loss += float(loss.detach().cpu()) * batch_labels.size(0)
            total_correct += int((pred == batch_labels).sum().item())
            total_count += int(batch_labels.size(0))

            preds.extend(pred.cpu().numpy().tolist())
            labels.extend(batch_labels.cpu().numpy().tolist())
            probs_all.extend(probs.cpu().numpy())
            reprs_all.extend(outputs["fused_repr"].cpu().numpy())

    avg_loss = total_loss / max(total_count, 1)
    accuracy = total_correct / max(total_count, 1)
    precision = precision_score(labels, preds, average="macro", zero_division=0)
    recall = recall_score(labels, preds, average="macro", zero_division=0)
    f1 = f1_score(labels, preds, average="macro", zero_division=0)
    auroc = safe_multiclass_auroc(np.asarray(labels), np.asarray(probs_all))

    return {
        "loss": float(avg_loss),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auroc": float(auroc),
        "preds": np.asarray(preds),
        "labels": np.asarray(labels),
        "probs": np.asarray(probs_all),
        "reprs": np.asarray(reprs_all),
    }


def train_one_model(
    train_loader,
    val_loader,
    relation_matrix: torch.Tensor,
    num_classes: int,
    cfg: ExperimentConfig,
    device: torch.device,
    train_eval_loader=None,
):
    model = scTransDualView(cfg, num_classes=num_classes).to(device)
    optimizer = optim.AdamW(
        model.parameters(), lr=cfg.transformer_lr, weight_decay=cfg.transformer_weight_decay
    )
    train_labels_for_weights = None
    if hasattr(train_loader, "dataset") and hasattr(train_loader.dataset, "tensors") and len(train_loader.dataset.tensors) >= 3:
        train_labels_for_weights = train_loader.dataset.tensors[2]
    class_weights = compute_class_balance_weights(train_labels_for_weights, num_classes, cfg)

    best_state = None
    best_val_f1 = -float("inf")
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(cfg.n_epochs):
        model.train()
        running_loss, running_correct, running_total = 0.0, 0, 0
        component_sums: dict[str, float] = {}

        for batch_reconstructed, batch_measured, batch_labels in train_loader:
            batch_reconstructed = batch_reconstructed.to(device)
            batch_measured = batch_measured.to(device)
            batch_labels = batch_labels.to(device)
            batch_size = int(batch_labels.size(0))

            optimizer.zero_grad()
            outputs = model.forward_dual_view(batch_reconstructed, batch_measured, relation_matrix=relation_matrix)
            loss, loss_terms = dual_view_loss(outputs, batch_labels, cfg, class_weights=class_weights)
            batch_component_terms = {
                "fused_ce": loss_terms["ce_fused"],
                "view_kl": cfg.consistency_kl_weight * loss_terms["consistency_kl"],
                "total": loss_terms["total"],
            }
            loss.backward()
            optimizer.step()

            fused_logits = outputs["fused_logits"]
            pred = fused_logits.argmax(dim=1)
            running_loss += float(loss.detach().cpu()) * batch_size
            running_correct += int((pred == batch_labels).sum().item())
            running_total += batch_size
            _update_component_sums(component_sums, batch_component_terms, batch_size)

        train_loss = running_loss / max(running_total, 1)
        component_means = _average_component_sums(component_sums, running_total)
        metric_train_loader = train_eval_loader if train_eval_loader is not None else train_loader
        train_metrics = evaluate_dual_view(model, metric_train_loader, relation_matrix, num_classes, cfg, device)
        train_f1 = train_metrics["f1"]
        val_metrics = evaluate_dual_view(model, val_loader, relation_matrix, num_classes, cfg, device)
        val_loss = val_metrics["loss"]
        val_f1 = val_metrics["f1"]

        if (epoch == 0) or ((epoch + 1) % max(cfg.verbose_epoch_interval, 1) == 0) or (epoch + 1 == cfg.n_epochs):
            print(
                f"    Epoch {epoch + 1:03d}/{cfg.n_epochs:03d} | "
                f"train_loss={train_loss:.4f} train_macro_f1={train_f1:.4f} | "
                f"val_loss={val_loss:.4f} val_macro_f1={val_f1:.4f}"
            )
            if cfg.log_loss_components:
                print(f"      loss_terms: {_format_component_line(component_means)}")

        improved = (val_f1 > best_val_f1) or (abs(val_f1 - best_val_f1) < 1e-8 and val_loss < best_val_loss)
        if improved:
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= cfg.transformer_early_stopping_patience:
            print(f"    Early stopping at epoch {epoch + 1}.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model
