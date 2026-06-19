"""PyTorch losses for geometry-first and form--law learning.

The functions are intentionally small and reusable; the large benchmark scripts
compose them with models, datasets, and experiment logging.
"""

from __future__ import annotations

from typing import Tuple


def require_torch():
    try:
        import torch
        return torch
    except Exception as exc:
        raise RuntimeError("PyTorch is required for form_law.losses") from exc


def pairwise_squared_distances_torch(z):
    """Pairwise squared distances for a tensor of shape (batch, dim)."""
    torch = require_torch()
    if z.ndim != 2:
        raise ValueError("z must have shape (batch, dim).")
    norms = (z ** 2).sum(dim=1, keepdim=True)
    return torch.clamp(norms + norms.t() - 2.0 * (z @ z.t()), min=0.0)


def graph_smoothness_loss(z, k: int = 8):
    """Batch k-NN graph smoothness loss used for local-geometry regularization."""
    torch = require_torch()
    batch = z.size(0)
    if batch <= 1:
        return torch.tensor(0.0, device=z.device)
    k = int(max(1, min(k, batch - 1)))
    with torch.no_grad():
        d2 = pairwise_squared_distances_torch(z)
        knn_idx = torch.argsort(d2, dim=1)[:, 1 : k + 1]
    diffs = []
    for i in range(batch):
        diff = z[knn_idx[i]] - z[i].unsqueeze(0)
        diffs.append((diff * diff).sum(dim=1))
    return torch.cat(diffs, dim=0).mean()


def intrinsic_dimension_torch(z, eps: float = 1e-8):
    """Participation-ratio intrinsic dimension estimate for a latent batch."""
    torch = require_torch()
    if z.size(0) < 2:
        return torch.tensor(1.0, device=z.device)
    centered = z - z.mean(dim=0, keepdim=True)
    cov = centered.t() @ centered / max(1, centered.size(0) - 1)
    eigvals = torch.linalg.eigvalsh(cov)
    eigvals = torch.relu(eigvals) + eps
    return (eigvals.sum() ** 2) / (eigvals * eigvals).sum()


def intrinsic_dimension_penalty(z, target_dim: float = 16.0):
    """Quadratic penalty that steers participation-ratio dimension to target_dim."""
    dim = intrinsic_dimension_torch(z)
    loss = ((dim - target_dim) ** 2) / (target_dim ** 2)
    return loss, dim


def variance_floor_loss(z, floor: float = 1.0):
    """Anti-collapse variance floor similar in spirit to VICReg-style objectives."""
    torch = require_torch()
    std = torch.sqrt(z.var(dim=0) + 1e-6)
    return torch.mean(torch.relu(floor - std))
