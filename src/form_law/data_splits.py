"""Data split helpers for low-label and geometry-first experiments."""

from __future__ import annotations

from typing import Tuple
import numpy as np


def stratified_subset_indices(labels, frac: float, seed: int, min_per_class: int = 1) -> np.ndarray:
    """Return class-balanced indices for a low-label subset."""
    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional.")
    if not (0.0 < frac <= 1.0):
        raise ValueError("frac must be in (0, 1].")
    rng = np.random.default_rng(seed)
    selected = []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        k = max(min_per_class, int(round(frac * len(idx))))
        k = min(k, len(idx))
        selected.extend(rng.choice(idx, size=k, replace=False).tolist())
    selected = np.asarray(selected, dtype=int)
    rng.shuffle(selected)
    return selected


def stratified_train_val_split(labels, val_frac: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return stratified train/validation index arrays with robust fallback."""
    labels = np.asarray(labels)
    if not (0.0 < val_frac < 1.0):
        raise ValueError("val_frac must be in (0, 1).")
    try:
        from sklearn.model_selection import StratifiedShuffleSplit
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
        train_idx, val_idx = next(splitter.split(np.zeros(len(labels)), labels))
        return train_idx, val_idx
    except Exception:
        rng = np.random.default_rng(seed)
        idx = np.arange(len(labels))
        rng.shuffle(idx)
        cut = max(1, int((1.0 - val_frac) * len(idx)))
        return idx[:cut], idx[cut:]
