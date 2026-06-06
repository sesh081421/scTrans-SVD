from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .config import ExperimentConfig
from .utils import to_dense_numpy


class PseudoHuberLoss(nn.Module):
    def __init__(self, delta: float):
        super().__init__()
        self.delta = float(delta)

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        error = y_true - y_pred
        return torch.mean(self.delta ** 2 * (torch.sqrt(1 + (error / self.delta) ** 2) - 1))


def svd_embedding(X, m: int, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    X_np = to_dense_numpy(X)
    X_tensor = torch.tensor(X_np, dtype=torch.float32, device=device)
    U, S, V = torch.svd(X_tensor)
    m = min(m, U.shape[1], V.shape[1], S.shape[0])
    A = torch.matmul(U[:, :m], torch.diag(torch.sqrt(S[:m])))
    B = torch.matmul(V[:, :m], torch.diag(torch.sqrt(S[:m])))
    return A.detach().cpu().numpy(), B.detach().cpu().numpy()


def optimize_matrix_factorization(
    X,
    A_init: np.ndarray,
    B_init: np.ndarray,
    cfg: ExperimentConfig,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X_np = to_dense_numpy(X)
    rank = min(cfg.rank, A_init.shape[1], B_init.shape[1])

    X_tensor = torch.tensor(X_np, dtype=torch.float32, device=device)
    U = torch.tensor(A_init[:, :rank], dtype=torch.float32, requires_grad=True, device=device)
    V = torch.tensor(B_init[:, :rank].T, dtype=torch.float32, requires_grad=True, device=device)

    criterion = PseudoHuberLoss(delta=cfg.pseudo_huber_delta)
    optimizer = optim.AdamW([U, V], lr=cfg.learning_rate_svd, weight_decay=cfg.weight_decay_svd)

    best_loss = float("inf")
    best_U = None
    best_V = None
    patience_counter = 0

    for _ in range(cfg.num_epochs_svd):
        predicted_X = torch.mm(U, V)
        loss = criterion(predicted_X, X_tensor)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if loss.item() < best_loss:
            best_loss = loss.item()
            best_U = U.detach().clone()
            best_V = V.detach().clone()
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= cfg.early_stopping_patience_svd:
            break

    if best_U is None:
        best_U = U.detach().clone()
        best_V = V.detach().clone()

    U_np = best_U.detach().cpu().numpy()
    V_np = best_V.detach().cpu().numpy()  # shape: rank x genes
    reconstructed_X = np.dot(U_np, V_np)
    return U_np, V_np, reconstructed_X.astype(np.float32)


def infer_cell_factors_closed_form(
    X,
    V: np.ndarray,
    ridge: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    X_np = to_dense_numpy(X).astype(np.float32)
    V = np.asarray(V, dtype=np.float32)
    rank = V.shape[0]
    gram = V @ V.T
    gram = gram + ridge * np.eye(rank, dtype=np.float32)
    inv_gram = np.linalg.pinv(gram)
    U = X_np @ V.T @ inv_gram
    reconstructed = U @ V
    return U.astype(np.float32), reconstructed.astype(np.float32)
