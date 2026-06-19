#!/usr/bin/env python3
"""
vgib_geo_first_cifar.py

V-GIB style geometry-first vs data-first on CIFAR-10.

- Stage 1: Geometry-first V-GIB pretraining
    Encoder + MI head trained with:
        L_geo = w_smooth * smoothness(z) + w_dim * intrinsic_dim_penalty(z)
        L_mi  = cross_entropy(mi_head(z), y)      # supervised MI surrogate
        L_total = alpha_mi * L_mi + L_geo

- Stage 2: Calibration / supervised fine-tuning
    (A) Data-first: fresh encoder+head, CE only.
    (B) Geometry-first: copy pretrained encoder, calibrate with
        L = CE + lambda_calib_geom * smoothness(z)

Outputs:
    - results/vgib_cifar/metrics_vgib_cifar.csv
    - results/vgib_cifar/geom_pretrain_history.csv
    - results/vgib_cifar/latent_tsne_baseline.png
    - results/vgib_cifar/latent_tsne_geomfirst.png
    - results/vgib_cifar/geom_curv_dim.png
"""

import os
import time
import random
from dataclasses import dataclass
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Subset

import torchvision
import torchvision.transforms as T

from sklearn.manifold import TSNE


# -----------------------------
# Global settings
# -----------------------------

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
    print(f"[INFO] Saved CSV: {path}")


# -----------------------------
# Model definitions
# -----------------------------

class ConvEncoder(nn.Module):
    """Compact Conv encoder for CIFAR-10 -> latent z."""
    def __init__(self, z_dim: int = 128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),  # 32x32
            nn.ReLU(),
            nn.MaxPool2d(2),                             # 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),                             # 8x8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),                # 1x1
        )
        self.fc = nn.Linear(128, z_dim)

    def forward(self, x):
        h = self.conv(x)
        h = h.view(h.size(0), -1)
        z = self.fc(h)
        return z


class LinearHead(nn.Module):
    """Linear classification head."""
    def __init__(self, z_dim: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(z_dim, num_classes)

    def forward(self, z):
        return self.fc(z)


# -----------------------------
# Geometry utilities
# -----------------------------

def pairwise_distances(z: torch.Tensor) -> torch.Tensor:
    """
    Pairwise squared Euclidean distances for batch [B, d].
    """
    z_norm = (z ** 2).sum(dim=1, keepdim=True)  # [B,1]
    dist = z_norm + z_norm.t() - 2.0 * (z @ z.t())
    dist = torch.clamp(dist, min=0.0)
    return dist


def smoothness_loss(z: torch.Tensor, k: int = 8) -> torch.Tensor:
    """
    Graph smoothness proxy:
    - Build k-NN graph in latent space.
    - Penalize squared differences between neighbors.
    Encourages locally flat / low-curvature manifold.
    """
    B = z.size(0)
    if B <= 1:
        return torch.tensor(0.0, device=z.device)

    with torch.no_grad():
        dist = pairwise_distances(z)  # [B,B]
        knn_idx = torch.argsort(dist, dim=1)[:, 1:k+1]  # skip self

    diffs = []
    for i in range(B):
        neigh = z[knn_idx[i]]  # [k,d]
        diff = neigh - z[i].unsqueeze(0)
        diffs.append((diff ** 2).sum(dim=1))
    diffs = torch.cat(diffs, dim=0)
    return diffs.mean()


def intrinsic_dim_estimate(z: torch.Tensor) -> torch.Tensor:
    """
    Intrinsic dimension estimate via participation ratio on batch covariance.
    dim_est = (sum λ)^2 / sum λ^2
    """
    if z.size(0) < 2:
        return torch.tensor(1.0, device=z.device)

    z_centered = z - z.mean(dim=0, keepdim=True)
    cov = (z_centered.t() @ z_centered) / (z_centered.size(0) - 1)  # [d,d]
    eigvals = torch.linalg.eigvalsh(cov)  # real symmetric
    eigvals = torch.relu(eigvals) + 1e-8
    num = eigvals.sum() ** 2
    denom = (eigvals ** 2).sum()
    dim_est = num / denom
    return dim_est


def intrinsic_dim_penalty(z: torch.Tensor, target_dim: float = 16.0) -> torch.Tensor:
    dim_est = intrinsic_dim_estimate(z)
    return ((dim_est - target_dim) ** 2) / (target_dim ** 2), dim_est


# -----------------------------
# Dataset & sampling
# -----------------------------

def make_cifar10_loaders(batch_size: int = 128):
    transform = T.Compose([
        T.ToTensor(),
    ])
    train_full = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform
    )
    test_set = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform
    )

    n_train = len(train_full)
    n_val = int(0.1 * n_train)
    n_train_main = n_train - n_val
    train_main, val_set = random_split(train_full, [n_train_main, n_val])

    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    return train_main, val_set, test_set, val_loader, test_loader


def subsample_labeled_indices(train_set, fraction: float, per_class: bool = True) -> List[int]:
    """
    Subsample indices from train_set with approximate class balance.
    """
    n = len(train_set)
    if not per_class:
        k = max(10, int(fraction * n))
        return np.random.choice(range(n), size=k, replace=False).tolist()

    # Build label array
    labels = []
    for i in range(n):
        _, y = train_set[i]
        labels.append(int(y))
    labels = np.array(labels)
    num_classes = len(np.unique(labels))

    idx_per_class = {c: np.where(labels == c)[0] for c in range(num_classes)}
    k_total = max(10 * num_classes, int(fraction * n))
    k_per_class = max(1, k_total // num_classes)

    chosen = []
    for c in range(num_classes):
        idxs = idx_per_class[c]
        if len(idxs) <= k_per_class:
            chosen.extend(idxs.tolist())
        else:
            chosen.extend(
                np.random.choice(idxs, size=k_per_class, replace=False).tolist()
            )
    return chosen


# -----------------------------
# Training helpers
# -----------------------------

def evaluate_encoder_head(
    encoder: nn.Module,
    head: nn.Module,
    loader: DataLoader
) -> Tuple[float, float]:
    encoder.eval()
    head.eval()
    ce = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            z = encoder(xb)
            logits = head(z)
            loss = ce(logits, yb)
            total_loss += loss.item() * xb.size(0)
            preds = logits.argmax(dim=1)
            total_correct += (preds == yb).sum().item()
            total += xb.size(0)
    return total_loss / total, total_correct / total


def train_data_first(
    encoder: nn.Module,
    head: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float = 1e-3
) -> Dict[str, List[float]]:
    """
    Baseline: end-to-end CE only.
    """
    encoder.train()
    head.train()
    params = list(encoder.parameters()) + list(head.parameters())
    opt = optim.Adam(params, lr=lr)
    ce = nn.CrossEntropyLoss()

    history = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    for ep in range(1, epochs + 1):
        encoder.train()
        head.train()
        total_loss = 0.0
        total_correct = 0
        total = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            z = encoder(xb)
            logits = head(z)
            loss = ce(logits, yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * xb.size(0)
            preds = logits.argmax(dim=1)
            total_correct += (preds == yb).sum().item()
            total += xb.size(0)

        train_loss = total_loss / total
        train_acc = total_correct / total
        val_loss, val_acc = evaluate_encoder_head(encoder, head, val_loader)

        history["epoch"].append(ep)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"[Data-first] Epoch {ep}/{epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
        )

    return history


def train_vgib_geometry(
    encoder: nn.Module,
    mi_head: nn.Module,
    loader: DataLoader,
    epochs: int,
    alpha_mi: float = 0.5,
    w_smooth: float = 1.0,
    w_dim: float = 0.1,
    target_dim: float = 16.0,
    lr: float = 1e-3
) -> Dict[str, List[float]]:
    """
    V-GIB style geometry-first pretraining:
        L_total = alpha_mi * CE(mi_head(z), y)
                  + w_smooth * smoothness(z)
                  + w_dim * intrinsic_dim_penalty(z)
    """
    encoder.train()
    mi_head.train()
    opt = optim.Adam(list(encoder.parameters()) + list(mi_head.parameters()), lr=lr)
    ce = nn.CrossEntropyLoss()

    hist = {
        "epoch": [],
        "loss_total": [],
        "loss_mi": [],
        "loss_smooth": [],
        "loss_dim": [],
        "dim_est": [],
    }

    for ep in range(1, epochs + 1):
        total_L = total_mi = total_sm = total_dim = total_dim_est = 0.0
        total_batches = 0

        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            z = encoder(xb)
            logits = mi_head(z)

            loss_mi = ce(logits, yb)  # supervised MI surrogate
            loss_s = smoothness_loss(z)
            loss_d, dim_est = intrinsic_dim_penalty(z, target_dim=target_dim)

            loss = alpha_mi * loss_mi + w_smooth * loss_s + w_dim * loss_d
            loss.backward()
            opt.step()

            total_L += loss.item()
            total_mi += loss_mi.item()
            total_sm += loss_s.item()
            total_dim += loss_d.item()
            total_dim_est += dim_est.item()
            total_batches += 1

        avg_L = total_L / total_batches
        avg_mi = total_mi / total_batches
        avg_sm = total_sm / total_batches
        avg_dim = total_dim / total_batches
        avg_dim_est = total_dim_est / total_batches

        hist["epoch"].append(ep)
        hist["loss_total"].append(avg_L)
        hist["loss_mi"].append(avg_mi)
        hist["loss_smooth"].append(avg_sm)
        hist["loss_dim"].append(avg_dim)
        hist["dim_est"].append(avg_dim_est)

        print(
            f"[V-GIB Geo] Epoch {ep}/{epochs} "
            f"L={avg_L:.4f} MI={avg_mi:.4f} "
            f"smooth={avg_sm:.4f} dim_loss={avg_dim:.4f} dim_est={avg_dim_est:.2f}"
        )

    return hist


def train_geom_first_calibration(
    encoder: nn.Module,
    head: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float = 5e-4,
    lambda_geom: float = 0.3
) -> Dict[str, List[float]]:
    """
    Calibration stage for geometry-first:
        L = CE + lambda_geom * smoothness(z)
    Encoder is allowed to adapt (not frozen), but geometry still shapes gradients.
    """
    encoder.train()
    head.train()
    params = list(encoder.parameters()) + list(head.parameters())
    opt = optim.Adam(params, lr=lr)
    ce = nn.CrossEntropyLoss()

    hist = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "train_smooth": [],
    }

    for ep in range(1, epochs + 1):
        encoder.train()
        head.train()
        total_loss = 0.0
        total_correct = 0
        total = 0
        total_smooth = 0.0
        total_batches = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            z = encoder(xb)
            logits = head(z)
            loss_sup = ce(logits, yb)
            loss_geom = smoothness_loss(z)
            loss = loss_sup + lambda_geom * loss_geom
            loss.backward()
            opt.step()

            total_loss += loss.item() * xb.size(0)
            total_smooth += loss_geom.item()
            preds = logits.argmax(dim=1)
            total_correct += (preds == yb).sum().item()
            total += xb.size(0)
            total_batches += 1

        train_loss = total_loss / total
        train_acc = total_correct / total
        avg_smooth = total_smooth / total_batches
        val_loss, val_acc = evaluate_encoder_head(encoder, head, val_loader)

        hist["epoch"].append(ep)
        hist["train_loss"].append(train_loss)
        hist["train_acc"].append(train_acc)
        hist["val_loss"].append(val_loss)
        hist["val_acc"].append(val_acc)
        hist["train_smooth"].append(avg_smooth)

        print(
            f"[Geom-first calib] Epoch {ep}/{epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f} "
            f"smooth={avg_smooth:.4f}"
        )

    return hist


# -----------------------------
# Visualization
# -----------------------------

def collect_latent(
    encoder: nn.Module,
    loader: DataLoader,
    max_samples: int = 2000
) -> Tuple[np.ndarray, np.ndarray]:
    encoder.eval()
    Z_list, Y_list = [], []
    count = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            z = encoder(xb)
            Z_list.append(z.cpu().numpy())
            Y_list.append(yb.numpy())
            count += xb.size(0)
            if count >= max_samples:
                break
    Z = np.concatenate(Z_list, axis=0)
    Y = np.concatenate(Y_list, axis=0)
    return Z, Y


def plot_tsne_comparison(
    encoder_df: nn.Module,
    encoder_gf: nn.Module,
    test_loader: DataLoader,
    out_path: str,
    max_samples: int = 2000
):
    print("[VIS] Computing t-SNE embeddings...")
    Z_df, Y_df = collect_latent(encoder_df, test_loader, max_samples=max_samples)
    Z_gf, Y_gf = collect_latent(encoder_gf, test_loader, max_samples=max_samples)

    tsne = TSNE(n_components=2, perplexity=30, learning_rate="auto", init="random")
    Z_df_2d = tsne.fit_transform(Z_df)
    Z_gf_2d = tsne.fit_transform(Z_gf)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, Z, Y, title in zip(
        axes,
        [Z_df_2d, Z_gf_2d],
        [Y_df, Y_gf],
        ["Data-first latent t-SNE", "V-GIB geometry-first latent t-SNE"],
    ):
        sc = ax.scatter(Z[:, 0], Z[:, 1], c=Y, cmap="tab10", s=3, alpha=0.7)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[VIS] Saved t-SNE comparison to {out_path}")


def plot_geom_losses(
    history: Dict[str, List[float]],
    out_path: str
):
    epochs = history["epoch"]
    plt.figure(figsize=(8, 4))
    plt.plot(epochs, history["loss_smooth"], label="smoothness_loss")
    plt.plot(epochs, history["loss_dim"], label="dim_loss")
    plt.plot(epochs, history["dim_est"], label="dim_estimate")
    plt.xlabel("Epoch")
    plt.legend()
    plt.title("Geometry pretraining: smoothness & intrinsic dimension")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[VIS] Saved geometry loss plot to {out_path}")


# -----------------------------
# Config & main experiment
# -----------------------------

@dataclass
class VGibConfig:
    batch_size: int = 128
    z_dim: int = 128
    geom_epochs: int = 80
    calib_epochs: int = 80
    data_first_epochs: int = 100
    alpha_mi: float = 0.5
    w_smooth: float = 1.0
    w_dim: float = 0.1
    target_dim: float = 16.0
    lambda_calib_geom: float = 0.3
    geom_lr: float = 1e-3
    calib_lr: float = 5e-4
    df_lr: float = 1e-3
    label_fractions: Tuple[float, ...] = (0.01, 0.05)  # 1%, 5% labels


def main():
    set_seed(123)
    out_dir = os.path.join("results", "vgib_cifar")
    ensure_dir(out_dir)

    cfg = VGibConfig()

    print("[DATA] Loading CIFAR-10...")
    train_main, val_set, test_set, val_loader, test_loader = make_cifar10_loaders(
        batch_size=cfg.batch_size
    )
    full_geom_loader = DataLoader(train_main, batch_size=cfg.batch_size, shuffle=True)

    # -------------------------
    # Stage 1: V-GIB geometry-first pretraining
    # -------------------------
    print("\n[STAGE 1] V-GIB geometry-first pretraining...")
    encoder_geom = ConvEncoder(z_dim=cfg.z_dim).to(DEVICE)
    mi_head = LinearHead(z_dim=cfg.z_dim, num_classes=10).to(DEVICE)

    t0 = time.time()
    geom_hist = train_vgib_geometry(
        encoder_geom,
        mi_head,
        full_geom_loader,
        epochs=cfg.geom_epochs,
        alpha_mi=cfg.alpha_mi,
        w_smooth=cfg.w_smooth,
        w_dim=cfg.w_dim,
        target_dim=cfg.target_dim,
        lr=cfg.geom_lr,
    )
    geom_time = time.time() - t0
    print(f"[TIME] Geometry pretraining took {geom_time:.1f} seconds")

    geom_hist_df = pd.DataFrame(geom_hist)
    geom_hist_path = os.path.join(out_dir, "geom_pretrain_history.csv")
    geom_hist_df.to_csv(geom_hist_path, index=False)
    print(f"[INFO] Saved geometry pretraining history: {geom_hist_path}")

    plot_geom_losses(geom_hist, os.path.join(out_dir, "geom_curv_dim.png"))

    # -------------------------
    # Stage 2: For each label fraction, run data-first and geometry-first
    # -------------------------

    metrics_rows: List[Dict] = []
    
    for frac in cfg.label_fractions:
        print(f"\n[STAGE 2] Label fraction = {frac:.3f}")
        labeled_idx = subsample_labeled_indices(train_main, fraction=frac, per_class=True)
        labeled_ds = Subset(train_main, labeled_idx)
        labeled_loader = DataLoader(labeled_ds, batch_size=cfg.batch_size, shuffle=True)
    
        # -----------------
        # (A) Data-first baseline
        # -----------------
        encoder_df = ConvEncoder(z_dim=cfg.z_dim).to(DEVICE)
        head_df = LinearHead(z_dim=cfg.z_dim, num_classes=10).to(DEVICE)
        df_hist = train_data_first(
            encoder_df, head_df,
            labeled_loader, val_loader,
            epochs=cfg.data_first_epochs, lr=cfg.df_lr,
        )
        df_test_loss, df_test_acc = evaluate_encoder_head(encoder_df, head_df, test_loader)
    
        # -----------------
        # (B) Geometry-first (full model)
        # -----------------
        encoder_gf = ConvEncoder(z_dim=cfg.z_dim).to(DEVICE)
        encoder_gf.load_state_dict(encoder_geom.state_dict())
        head_gf = LinearHead(z_dim=cfg.z_dim, num_classes=10).to(DEVICE)
        gf_hist = train_geom_first_calibration(
            encoder_gf, head_gf,
            labeled_loader, val_loader,
            epochs=cfg.calib_epochs, lr=cfg.calib_lr,
            lambda_geom=cfg.lambda_calib_geom,
        )
        gf_test_loss, gf_test_acc = evaluate_encoder_head(encoder_gf, head_gf, test_loader)
    
        # -----------------
        # (C) Ablation: No Smoothness (keep intrinsic dimension)
        # -----------------
        encoder_nosm = ConvEncoder(z_dim=cfg.z_dim).to(DEVICE)
        encoder_nosm.load_state_dict(encoder_geom.state_dict())
        head_nosm = LinearHead(z_dim=cfg.z_dim, num_classes=10).to(DEVICE)
    
        def train_no_smoothness(encoder, head, loader, val_loader):
            encoder.train(); head.train()
            opt = optim.Adam(list(encoder.parameters()) + list(head.parameters()), lr=cfg.calib_lr)
            ce = nn.CrossEntropyLoss()
            for ep in range(cfg.calib_epochs):
                for xb, yb in loader:
                    xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                    opt.zero_grad()
                    z = encoder(xb)
                    logits = head(z)
                    loss = ce(logits, yb)  # no smoothness term
                    loss.backward()
                    opt.step()
            return evaluate_encoder_head(encoder, head, val_loader)
    
        _, nosm_val_acc = train_no_smoothness(encoder_nosm, head_nosm, labeled_loader, val_loader)
        _, nosm_test_acc = evaluate_encoder_head(encoder_nosm, head_nosm, test_loader)
    
        # -----------------
        # (D) Ablation: No intrinsic dimension (keep smoothness)
        # -----------------
        encoder_nodim = ConvEncoder(z_dim=cfg.z_dim).to(DEVICE)
        encoder_nodim.load_state_dict(encoder_geom.state_dict())
        head_nodim = LinearHead(z_dim=cfg.z_dim, num_classes=10).to(DEVICE)
    
        def train_no_intrinsic_dim(encoder, head, loader, val_loader):
            encoder.train(); head.train()
            opt = optim.Adam(list(encoder.parameters()) + list(head.parameters()), lr=cfg.calib_lr)
            ce = nn.CrossEntropyLoss()
            for ep in range(cfg.calib_epochs):
                for xb, yb in loader:
                    xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                    opt.zero_grad()
                    z = encoder(xb)
                    logits = head(z)
                    loss_sup = ce(logits, yb)
                    loss_s = smoothness_loss(z)
                    loss = loss_sup + cfg.lambda_calib_geom * loss_s
                    loss.backward()
                    opt.step()
            return evaluate_encoder_head(encoder, head, val_loader)
    
        _, nodim_val_acc = train_no_intrinsic_dim(encoder_nodim, head_nodim, labeled_loader, val_loader)
        _, nodim_test_acc = evaluate_encoder_head(encoder_nodim, head_nodim, test_loader)
    
        metrics_rows.append({
            "label_fraction": frac,
            "n_labeled": len(labeled_idx),
    
            "data_first_test_acc": df_test_acc,
            "geom_first_test_acc": gf_test_acc,
            "no_smooth_test_acc": nosm_test_acc,
            "no_dim_test_acc": nodim_test_acc,
        })

    metrics_path = os.path.join(out_dir, "metrics_label_scaling_and_ablations.csv")
    save_metrics_csv(metrics_rows, metrics_path)


if __name__ == "__main__":
    main()
