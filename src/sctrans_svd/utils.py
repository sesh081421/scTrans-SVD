from __future__ import annotations

import json
import logging
import math
import os
import random
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def to_dense_numpy(x) -> np.ndarray:
    if hasattr(x, "toarray"):
        x = x.toarray()
    return np.asarray(x, dtype=np.float32)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(obj, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def get_safe_stratify_labels(y) -> np.ndarray | None:
    y = np.asarray(y)
    if y.ndim != 1:
        y = y.reshape(-1)
    unique, counts = np.unique(y, return_counts=True)
    if len(unique) < 2:
        return None
    if np.min(counts) < 2:
        return None
    return y


def pad_missing_columns(df: pd.DataFrame, target_columns: Sequence[str], fill_value: float = 0.0) -> pd.DataFrame:
    current = set(df.columns)
    missing = [c for c in target_columns if c not in current]
    if missing:
        missing_df = pd.DataFrame(fill_value, index=df.index, columns=missing)
        df = pd.concat([df, missing_df], axis=1)
    return df.loc[:, list(target_columns)].copy()


def summarize_array(x: Sequence[float]) -> dict:
    x = np.asarray(list(x), dtype=float)
    if x.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
        "min": float(np.min(x)),
        "max": float(np.max(x)),
    }


@contextmanager
def suppress_output(enabled: bool = True):
    if not enabled:
        yield
        return
    logger_names = [
        "celltypist",
        "celltypist.logger",
        "scanpy",
        "anndata",
    ]
    saved_levels: dict[str, int] = {}
    saved_disabled: dict[str, bool] = {}
    with open(os.devnull, "w", encoding="utf-8") as devnull:
        with ExitStack() as stack:
            stack.enter_context(redirect_stdout(devnull))
            stack.enter_context(redirect_stderr(devnull))
            for logger_name in logger_names:
                logger = logging.getLogger(logger_name)
                saved_levels[logger_name] = logger.level
                saved_disabled[logger_name] = logger.disabled
                logger.setLevel(logging.ERROR)
                logger.disabled = True
            try:
                yield
            finally:
                for logger_name in logger_names:
                    logger = logging.getLogger(logger_name)
                    logger.setLevel(saved_levels[logger_name])
                    logger.disabled = saved_disabled[logger_name]
