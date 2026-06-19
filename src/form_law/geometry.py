"""Geometry diagnostics used by geometry-first learning experiments."""

from __future__ import annotations

from typing import Optional
import numpy as np


def pairwise_squared_distances_np(x: np.ndarray) -> np.ndarray:
    """Return pairwise squared Euclidean distances for an array of shape (n, d)."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError("x must have shape (n_samples, n_features).")
    norms = np.sum(x * x, axis=1, keepdims=True)
    d2 = norms + norms.T - 2.0 * (x @ x.T)
    return np.maximum(d2, 0.0)


def participation_ratio_np(z: np.ndarray, eps: float = 1e-12) -> float:
    """Estimate intrinsic dimension by covariance participation ratio.

    The statistic is `(sum eigenvalues)^2 / sum(eigenvalues^2)` and is useful
    as a stable, low-cost proxy for effective latent dimension.
    """
    z = np.asarray(z, dtype=float)
    if z.ndim != 2:
        raise ValueError("z must have shape (n_samples, n_features).")
    if z.shape[0] < 2:
        return 1.0
    centered = z - np.mean(z, axis=0, keepdims=True)
    cov = centered.T @ centered / max(1, z.shape[0] - 1)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    denom = float(np.sum(eigvals * eigvals))
    if denom <= eps:
        return 0.0
    return float((np.sum(eigvals) ** 2) / denom)


def knn_graph_smoothness_np(z: np.ndarray, k: int = 8) -> float:
    """Average squared distance from each point to its k nearest neighbours.

    This is a diagnostic counterpart to the graph smoothness loss used in the
    training scripts. Lower values indicate tighter local geometry, but should
    be interpreted together with accuracy and robustness to avoid collapse.
    """
    z = np.asarray(z, dtype=float)
    if z.ndim != 2:
        raise ValueError("z must have shape (n_samples, n_features).")
    n = z.shape[0]
    if n <= 1:
        return 0.0
    k = int(max(1, min(k, n - 1)))
    d2 = pairwise_squared_distances_np(z)
    idx = np.argsort(d2, axis=1)[:, 1 : k + 1]
    vals = [d2[i, idx[i]] for i in range(n)]
    return float(np.mean(np.concatenate(vals)))


def trustworthiness_safe(x: np.ndarray, z: np.ndarray, n_neighbors: int = 10) -> Optional[float]:
    """Compute sklearn trustworthiness if sklearn is installed; otherwise None."""
    try:
        from sklearn.manifold import trustworthiness
        n = min(len(x), len(z))
        if n <= n_neighbors + 1:
            return None
        return float(trustworthiness(x[:n], z[:n], n_neighbors=n_neighbors))
    except Exception:
        return None
