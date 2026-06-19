#!/usr/bin/env python3
"""
run_learning_law_tabular.py

Complementary validation for the Learning Law on a non-vision, tabular dataset.

Dataset:
    - UCI Breast Cancer (via sklearn)

Comparison:
    (A) Data-first: supervised ERM on a small labeled subset.
    (B) Geometry-first: autoencoder + graph smoothness on full training set,
        then freeze encoder and train a linear head on small labeled subset.

Outputs (created under results/tabular_breast_cancer/):
    - metrics_tabular.csv
    - tabular_latent_scatter.pdf
    - tabular_training_curves.pdf
"""

import os
import time
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import os

BASE_SAVE_DIR = os.path.join(os.path.dirname(__file__), "learning_law_outputs")
os.makedirs(BASE_SAVE_DIR, exist_ok=True)

# -------------------------------------------------------------------------
# Global settings and small utilities
# -------------------------------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_metrics_csv(rows: List[Dict], path: str):
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"[INFO] Saved metrics to {path}")


# set global plotting style with larger fonts
plt.rcParams.update(
    {
        "font.size": 14,
        "axes.titlesize": 16,
        "axes.labelsize": 14,
        "legend.fontsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    }
)


# -------------------------------------------------------------------------
# Data handling: UCI Breast Cancer as a tabular dataset
# -------------------------------------------------------------------------

class TabularDataset(Dataset):
    """Simple wrapper around numpy arrays for torch DataLoader."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def make_tabular_loaders(
    test_size: float = 0.2,
    val_size: float = 0.2,
    batch_size: int = 64,
):
    """
    Load the UCI Breast Cancer dataset and create train/val/test splits.

    Splits:
    - Start from full dataset, split into train + test.
    - Further split train into train_main + val.
    """
    data = load_breast_cancer()
    X = data.data
    y = data.target

    # standardize features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_size, random_state=123, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=val_size,
        random_state=456,
        stratify=y_trainval,
    )

    train_ds = TabularDataset(X_train, y_train)
    val_ds = TabularDataset(X_val, y_val)
    test_ds = TabularDataset(X_test, y_test)

    train_loader_full = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_ds, val_ds, test_ds, train_loader_full, val_loader, test_loader


# -------------------------------------------------------------------------
# Geometry utilities: pairwise distances and smoothness loss
# -------------------------------------------------------------------------

def pairwise_distances(z: torch.Tensor) -> torch.Tensor:
    """
    Pairwise squared Euclidean distances for batch [B, d].
    """
    z_norm = (z ** 2).sum(dim=1, keepdim=True)  # [B,1]
    dist = z_norm + z_norm.t() - 2.0 * (z @ z.t())
    return torch.clamp(dist, min=0.0)


def smoothness_loss(z: torch.Tensor, k: int = 8) -> torch.Tensor:
    """
    Graph smoothness proxy:
    - Build k-NN graph in latent space on the batch.
    - Penalize squared differences between neighbors.

    Encourages locally smooth / low-curvature manifold.
    """
    B = z.size(0)
    if B <= 1:
        return torch.tensor(0.0, device=z.device)

    with torch.no_grad():
        dist = pairwise_distances(z)
        # sort distances per row, skip self index
        knn_idx = torch.argsort(dist, dim=1)[:, 1 : k + 1]

    diffs = []
    for i in range(B):
        neigh = z[knn_idx[i]]  # [k, d]
        diff = neigh - z[i].unsqueeze(0)
        diffs.append((diff ** 2).sum(dim=1))
    diffs = torch.cat(diffs, dim=0)
    return diffs.mean()


# -------------------------------------------------------------------------
# Models: simple MLP encoder/decoder and classifier head
# -------------------------------------------------------------------------

class MLPEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, z_dim: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, z_dim),
        )

    def forward(self, x):
        return self.net(x)


class MLPDecoder(nn.Module):
    def __init__(self, z_dim: int = 2, hidden: int = 64, out_dim: int = 30):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, z):
        return self.net(z)


class LinearHead(nn.Module):
    def __init__(self, z_dim: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(z_dim, num_classes)

    def forward(self, z):
        return self.fc(z)


# -------------------------------------------------------------------------
# Training helpers
# -------------------------------------------------------------------------

def train_autoencoder_geometry(
    encoder: nn.Module,
    decoder: nn.Module,
    loader: DataLoader,
    epochs: int = 100,
    lr: float = 1e-3,
    lambda_geom: float = 1.0,
) -> Dict[str, List[float]]:
    """
    Geometry-first autoencoder training:
        L = MSE reconstruction + lambda_geom * smoothness(z)
    """
    encoder.train()
    decoder.train()

    opt = optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=lr)
    mse = nn.MSELoss()

    history = {"epoch": [], "loss_total": [], "loss_rec": [], "loss_smooth": []}

    for ep in range(1, epochs + 1):
        tot, rec, sm, batches = 0.0, 0.0, 0.0, 0
        for xb, _ in loader:
            xb = xb.to(DEVICE)
            opt.zero_grad()
            z = encoder(xb)
            x_rec = decoder(z)
            loss_rec = mse(x_rec, xb)
            loss_sm = smoothness_loss(z)
            loss = loss_rec + lambda_geom * loss_sm
            loss.backward()
            opt.step()

            tot += loss.item()
            rec += loss_rec.item()
            sm += loss_sm.item()
            batches += 1

        history["epoch"].append(ep)
        history["loss_total"].append(tot / batches)
        history["loss_rec"].append(rec / batches)
        history["loss_smooth"].append(sm / batches)

        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(
                f"[AE] Epoch {ep}/{epochs} "
                f"total={tot/batches:.4f} rec={rec/batches:.4f} smooth={sm/batches:.4f}"
            )

    return history


def train_classifier(
    encoder: nn.Module,
    head: nn.Module,
    loader_train: DataLoader,
    loader_val: DataLoader,
    epochs: int = 100,
    lr: float = 1e-3,
    freeze_encoder: bool = False,
) -> Dict[str, List[float]]:
    """
    Supervised training of encoder + head.

    When freeze_encoder=True, encoder parameters are not updated (geometry-first calibration).
    """
    if freeze_encoder:
        for p in encoder.parameters():
            p.requires_grad = False

    encoder.to(DEVICE)
    head.to(DEVICE)

    params = list(head.parameters()) + ([] if freeze_encoder else list(encoder.parameters()))
    opt = optim.Adam(params, lr=lr)
    ce = nn.CrossEntropyLoss()

    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for ep in range(1, epochs + 1):
        encoder.train()
        head.train()
        t_loss, t_correct, t_total = 0.0, 0, 0

        for xb, yb in loader_train:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            z = encoder(xb)
            logits = head(z)
            loss = ce(logits, yb)
            loss.backward()
            opt.step()

            t_loss += loss.item() * xb.size(0)
            preds = logits.argmax(dim=1)
            t_correct += (preds == yb).sum().item()
            t_total += xb.size(0)

        train_loss = t_loss / t_total
        train_acc = t_correct / t_total

        # validation
        encoder.eval()
        head.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in loader_val:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                z = encoder(xb)
                logits = head(z)
                loss = ce(logits, yb)
                v_loss += loss.item() * xb.size(0)
                preds = logits.argmax(dim=1)
                v_correct += (preds == yb).sum().item()
                v_total += xb.size(0)
        val_loss = v_loss / v_total
        val_acc = v_correct / v_total

        history["epoch"].append(ep)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(
                f"[CLS] Epoch {ep}/{epochs} "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
            )

    return history


def evaluate_classifier(
    encoder: nn.Module,
    head: nn.Module,
    loader_test: DataLoader,
) -> Tuple[float, float]:
    """Return (test_loss, test_acc)."""
    encoder.eval()
    head.eval()
    ce = nn.CrossEntropyLoss()
    t_loss, t_correct, t_total = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in loader_test:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            z = encoder(xb)
            logits = head(z)
            loss = ce(logits, yb)
            t_loss += loss.item() * xb.size(0)
            preds = logits.argmax(dim=1)
            t_correct += (preds == yb).sum().item()
            t_total += xb.size(0)
    return t_loss / t_total, t_correct / t_total


# -------------------------------------------------------------------------
# Config and main experiment
# -------------------------------------------------------------------------

@dataclass
class TabularConfig:
    batch_size: int = 64
    ae_epochs: int = 80
    cls_epochs: int = 100
    ae_lr: float = 1e-3
    cls_lr: float = 1e-3
    lambda_geom: float = 1.0
    z_dim: int = 2
    label_fractions: Tuple[float, ...] = (0.05, 0.10, 0.20)


def subsample_labeled_indices(
    dataset: Dataset, labels: np.ndarray, fraction: float
) -> List[int]:
    """
    Subsample indices with approximate class balance.
    """
    n = len(dataset)
    k_total = max(20, int(fraction * n))  # at least some labels
    unique_labels = np.unique(labels)
    k_per_class = max(1, k_total // len(unique_labels))

    chosen = []
    for c in unique_labels:
        idx_c = np.where(labels == c)[0]
        if len(idx_c) <= k_per_class:
            chosen.extend(idx_c.tolist())
        else:
            chosen.extend(
                np.random.choice(idx_c, size=k_per_class, replace=False).tolist()
            )
    return chosen


def collect_latent(encoder: nn.Module, loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
    encoder.eval()
    Z_list, Y_list = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            z = encoder(xb)
            Z_list.append(z.cpu().numpy())
            Y_list.append(yb.numpy())
    Z = np.concatenate(Z_list, axis=0)
    Y = np.concatenate(Y_list, axis=0)
    return Z, Y


def plot_latent_scatter(
    encoder_df: nn.Module,
    encoder_gf: nn.Module,
    loader_test: DataLoader,
    out_path: str,
):
    """
    Scatter plot of 2D latent codes for data-first vs geometry-first.
    Assumes z_dim=2.
    """
    print("[VIS] Plotting latent scatter for tabular experiment...")
    Z_df, Y = collect_latent(encoder_df, loader_test)
    Z_gf, _ = collect_latent(encoder_gf, loader_test)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for ax, Z, title in zip(
        axes,
        [Z_df, Z_gf],
        ["Data-first latent", "Geometry-first latent"],
    ):
        sc = ax.scatter(Z[:, 0], Z[:, 1], c=Y, cmap="tab10", s=20, alpha=0.8)
        ax.set_title(title)
        ax.set_xlabel("z1")
        ax.set_ylabel("z2")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[VIS] Saved latent scatter to {out_path}")


def plot_training_curves(
    history_df: Dict[str, List[float]],
    history_gf: Dict[str, List[float]],
    out_path: str,
):
    """
    Plot train/val accuracy curves for data-first vs geometry-first.
    """
    print("[VIS] Plotting training curves for tabular experiment...")
    epochs_df = history_df["epoch"]
    epochs_gf = history_gf["epoch"]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs_df, history_df["train_acc"], label="DF train acc", linestyle="--")
    ax.plot(epochs_df, history_df["val_acc"], label="DF val acc")
    ax.plot(epochs_gf, history_gf["train_acc"], label="GF train acc", linestyle="--")
    ax.plot(epochs_gf, history_gf["val_acc"], label="GF val acc")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Tabular: data-first vs geometry-first")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[VIS] Saved training curves to {out_path}")


def main():
    set_seed(123)
    cfg = TabularConfig()

    base_dir = os.path.join(os.path.dirname(__file__), "learning_law_outputs")
    os.makedirs(BASE_SAVE_DIR, exist_ok=True)

    # base_dir = "results"
    ensure_dir(base_dir)
    out_dir = os.path.join(base_dir, "tabular_breast_cancer")
    ensure_dir(out_dir)

    print("[DATA] Loading UCI Breast Cancer dataset...")
    train_ds, val_ds, test_ds, full_train_loader, val_loader, test_loader = make_tabular_loaders(
        batch_size=cfg.batch_size
    )

    in_dim = train_ds.X.shape[1]
    num_classes = len(np.unique(train_ds.y.numpy()))

    # -----------------------------
    # Geometry-first autoencoder
    # -----------------------------
    print("\n[STAGE 1] Geometry-first autoencoder on tabular data...")
    encoder_geo = MLPEncoder(in_dim=in_dim, hidden=64, z_dim=cfg.z_dim).to(DEVICE)
    decoder_geo = MLPDecoder(z_dim=cfg.z_dim, hidden=64, out_dim=in_dim).to(DEVICE)

    t0 = time.time()
    hist_ae = train_autoencoder_geometry(
        encoder_geo,
        decoder_geo,
        full_train_loader,
        epochs=cfg.ae_epochs,
        lr=cfg.ae_lr,
        lambda_geom=cfg.lambda_geom,
    )
    geo_time = time.time() - t0
    print(f"[TIME] Geometry pretraining took {geo_time:.1f} seconds")

    # Save AE history
    df_ae = pd.DataFrame(hist_ae)
    df_ae.to_csv(os.path.join(out_dir, "ae_history_tabular.csv"), index=False)

    # convenience arrays for labels (for subsampling)
    y_train = train_ds.y.numpy()

    metrics_rows: List[Dict] = []

    for frac in cfg.label_fractions:
        print(f"\n[STAGE 2] Label fraction = {frac:.2f}")

        labeled_idx = subsample_labeled_indices(train_ds, y_train, fraction=frac)
        labeled_ds = Subset(train_ds, labeled_idx)
        labeled_loader = DataLoader(labeled_ds, batch_size=cfg.batch_size, shuffle=True)

        # -----------------
        # (A) Data-first baseline
        # -----------------
        encoder_df = MLPEncoder(in_dim=in_dim, hidden=64, z_dim=cfg.z_dim).to(DEVICE)
        head_df = LinearHead(z_dim=cfg.z_dim, num_classes=num_classes).to(DEVICE)

        print("[DF] Training data-first baseline...")
        hist_df = train_classifier(
            encoder_df,
            head_df,
            labeled_loader,
            val_loader,
            epochs=cfg.cls_epochs,
            lr=cfg.cls_lr,
            freeze_encoder=False,
        )
        df_test_loss, df_test_acc = evaluate_classifier(encoder_df, head_df, test_loader)

        # -----------------
        # (B) Geometry-first calibration (freeze encoder_geo)
        # -----------------
        encoder_gf = MLPEncoder(in_dim=in_dim, hidden=64, z_dim=cfg.z_dim).to(DEVICE)
        encoder_gf.load_state_dict(encoder_geo.state_dict())
        head_gf = LinearHead(z_dim=cfg.z_dim, num_classes=num_classes).to(DEVICE)

        print("[GF] Training geometry-first calibration...")
        hist_gf = train_classifier(
            encoder_gf,
            head_gf,
            labeled_loader,
            val_loader,
            epochs=cfg.cls_epochs,
            lr=cfg.cls_lr,
            freeze_encoder=True,
        )
        gf_test_loss, gf_test_acc = evaluate_classifier(encoder_gf, head_gf, test_loader)

        # record metrics
        metrics_rows.append(
            {
                "label_fraction": frac,
                "n_labeled": len(labeled_idx),
                "geo_pretrain_time": geo_time,
                "df_test_loss": df_test_loss,
                "df_test_acc": df_test_acc,
                "gf_test_loss": gf_test_loss,
                "gf_test_acc": gf_test_acc,
            }
        )

        # For the largest label fraction, also produce plots
        if frac == cfg.label_fractions[-1]:
            latent_path = os.path.join(out_dir, "tabular_latent_scatter.pdf")
            plot_latent_scatter(encoder_df, encoder_gf, test_loader, latent_path)

            curves_path = os.path.join(out_dir, "tabular_training_curves.pdf")
            plot_training_curves(hist_df, hist_gf, curves_path)

    # Save summary metrics
    metrics_path = os.path.join(out_dir, "metrics_tabular.csv")
    save_metrics_csv(metrics_rows, metrics_path)


if __name__ == "__main__":
    main()
