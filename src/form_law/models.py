"""Reusable reference models for Form--Law Learning experiments."""

from __future__ import annotations


def require_torch():
    try:
        import torch
        import torch.nn as nn
        return torch, nn
    except Exception as exc:
        raise RuntimeError("PyTorch is required for form_law.models") from exc


def make_mlp_encoder(in_dim: int, hidden: int = 64, z_dim: int = 16):
    """Small MLP encoder for tabular/synthetic experiments."""
    _, nn = require_torch()
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, z_dim),
    )


def make_mlp_decoder(z_dim: int, hidden: int, out_dim: int):
    """Small MLP decoder for reconstruction-based geometry pretraining."""
    _, nn = require_torch()
    return nn.Sequential(
        nn.Linear(z_dim, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, out_dim),
    )


def make_linear_head(z_dim: int, num_classes: int):
    """Linear calibration head."""
    _, nn = require_torch()
    return nn.Linear(z_dim, num_classes)
