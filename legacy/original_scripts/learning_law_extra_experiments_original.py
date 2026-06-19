#!/usr/bin/env python3
"""
learning_law_extra_experiments.py

Extra validation for the Learning Law:
- Dataset: CIFAR-10, low-label regime
- Methods: data-first ERM vs geometry-first (V-GIB style)
- Adds:
    * robustness to synthetic corruptions
    * quantitative geometry metrics (intrinsic dimension + trustworthiness)

Outputs in results/learning_law_extra/:
    - metrics_robustness.csv
    - metrics_geometry.csv
    - acc_vs_corruption_fracXX.pdf
    - geom_intrinsic_dim_fracXX.pdf
    - geom_trustworthiness_fracXX.pdf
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
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Subset

import torchvision
import torchvision.transforms as T

from sklearn.manifold import TSNE
from sklearn.manifold import trustworthiness as sk_trustworthiness


# =========================
# Global utilities
# =========================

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


def save_csv(rows: List[Dict], path: str):
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"[INFO] Saved CSV: {path}")


# =========================
# Models
# =========================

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
    """Linear classifier head."""
    def __init__(self, z_dim: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(z_dim, num_classes)

    def forward(self, z):
        return self.fc(z)


# =========================
# Geometry utilities
# =========================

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
    - build k-NN graph in latent space
    - penalize squared differences between neighbors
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


def intrinsic_dim_estimate(z: torch.Tensor) -> float:
    """
    Intrinsic dimension estimate via participation ratio on batch covariance.
    dim_est = (sum λ)^2 / sum λ^2
    """
    if z.size(0) < 2:
        return 1.0

    z_centered = z - z.mean(dim=0, keepdim=True)
    cov = (z_centered.t() @ z_centered) / (z_centered.size(0) - 1)  # [d,d]
    eigvals = torch.linalg.eigvalsh(cov)
    eigvals = torch.relu(eigvals) + 1e-8
    num = eigvals.sum() ** 2
    denom = (eigvals ** 2).sum()
    dim_est = (num / denom).item()
    return dim_est


def intrinsic_dim_penalty(z: torch.Tensor, target_dim: float = 16.0) -> Tuple[torch.Tensor, torch.Tensor]:
    dim_est = intrinsic_dim_estimate(z)
    dim_est_t = torch.tensor(dim_est, device=z.device)
    loss = ((dim_est_t - target_dim) ** 2) / (target_dim ** 2)
    return loss, dim_est_t


# =========================
# Data and corruptions
# =========================

def make_cifar10_splits(batch_size: int = 128):
    transform = T.Compose([T.ToTensor()])
    train_full = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform
    )
    test_clean = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform
    )

    n_train = len(train_full)
    n_val = int(0.1 * n_train)
    n_train_main = n_train - n_val
    train_main, val_set = random_split(train_full, [n_train_main, n_val])

    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader_clean = DataLoader(test_clean, batch_size=batch_size, shuffle=False)

    return train_main, val_set, test_clean, val_loader, test_loader_clean


def subsample_labeled_indices(train_set, fraction: float, per_class: bool = True) -> List[int]:
    """
    Subsample indices from train_set with approximate class balance.
    """
    n = len(train_set)
    if not per_class:
        k = max(10, int(fraction * n))
        return np.random.choice(range(n), size=k, replace=False).tolist()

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


class AddGaussianNoise(object):
    def __init__(self, std: float = 0.1):
        self.std = std

    def __call__(self, tensor):
        noise = torch.randn_like(tensor) * self.std
        out = tensor + noise
        return torch.clamp(out, 0.0, 1.0)


def make_corrupted_test_loader(corruption: str,
                               base_root: str = "./data",
                               batch_size: int = 128) -> DataLoader:
    """
    Build a CIFAR-10 test loader with a given corruption.
    """
    if corruption == "clean":
        transform = T.Compose([T.ToTensor()])
    elif corruption == "gaussian_noise":
        transform = T.Compose([
            T.ToTensor(),
            AddGaussianNoise(std=0.2),
        ])
    elif corruption == "blur":
        transform = T.Compose([
            T.GaussianBlur(kernel_size=5, sigma=1.0),
            T.ToTensor(),
        ])
    elif corruption == "contrast":
        transform = T.Compose([
            T.ColorJitter(contrast=0.8),
            T.ToTensor(),
        ])
    elif corruption == "brightness":
        transform = T.Compose([
            T.ColorJitter(brightness=0.8),
            T.ToTensor(),
        ])
    else:
        raise ValueError(f"Unknown corruption: {corruption}")

    test_set = torchvision.datasets.CIFAR10(
        root=base_root, train=False, download=True, transform=transform
    )
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    return test_loader


# =========================
# Training helpers
# =========================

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

        hist["epoch"].append(ep)
        hist["train_loss"].append(train_loss)
        hist["train_acc"].append(train_acc)
        hist["val_loss"].append(val_loss)
        hist["val_acc"].append(val_acc)

        print(
            f"[Data-first] Epoch {ep}/{epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
        )

    return hist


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
    Geometry-first pretraining:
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

            loss_mi = ce(logits, yb)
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
            f"[Geom pretrain] Epoch {ep}/{epochs} "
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
            f"[Geom calib] Epoch {ep}/{epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f} "
            f"smooth={avg_smooth:.4f}"
        )

    return hist


# =========================
# Geometry metrics on trained encoders
# =========================

def collect_latent_and_input(
    encoder: nn.Module,
    loader: DataLoader,
    max_samples: int = 2000
) -> Tuple[np.ndarray, np.ndarray]:
    encoder.eval()
    Z_list, X_list = [], []
    count = 0
    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(DEVICE)
            z = encoder(xb)
            Z_list.append(z.cpu().numpy())
            X_list.append(xb.cpu().numpy())
            count += xb.size(0)
            if count >= max_samples:
                break
    Z = np.concatenate(Z_list, axis=0)
    X = np.concatenate(X_list, axis=0)
    return X, Z


def compute_geometry_metrics(
    encoder: nn.Module,
    loader: DataLoader,
    max_samples: int = 2000,
    trust_k: int = 10
) -> Dict[str, float]:
    X, Z = collect_latent_and_input(encoder, loader, max_samples=max_samples)
    b, c, h, w = X.shape
    X_flat = X.reshape(b, -1)  # [N, 3*32*32]

    z_tensor = torch.from_numpy(Z).to(DEVICE).float()
    dim_est = intrinsic_dim_estimate(z_tensor)

    tw = sk_trustworthiness(X_flat, Z, n_neighbors=trust_k)

    return {
        "intrinsic_dim": dim_est,
        "trustworthiness": float(tw),
        "num_samples": b,
    }


# =========================
# Config and main experiment
# =========================

@dataclass
class ExtraConfig:
    batch_size: int = 128
    z_dim: int = 128
    geom_epochs: int = 60
    calib_epochs: int = 60
    data_first_epochs: int = 60
    alpha_mi: float = 0.5
    w_smooth: float = 1.0
    w_dim: float = 0.1
    target_dim: float = 16.0
    lambda_calib_geom: float = 0.3
    geom_lr: float = 1e-3
    calib_lr: float = 5e-4
    df_lr: float = 1e-3
    label_fractions: Tuple[float, ...] = (0.01, 0.05)
    corruptions: Tuple[str, ...] = ("clean", "gaussian_noise", "blur", "contrast", "brightness")


def plot_accuracy_vs_corruption(
    metrics_rows: List[Dict],
    frac: float,
    corruptions: List[str],
    out_path: str
):
    df = pd.DataFrame(metrics_rows)
    df_frac = df[df["label_fraction"] == frac]

    df_frac = df_frac.sort_values("corruption", key=lambda s: [corruptions.index(c) for c in s])

    x = np.arange(len(corruptions))
    acc_df = df_frac["acc_data_first"].values
    acc_gf = df_frac["acc_geom_first"].values

    plt.figure(figsize=(6, 4))
    plt.plot(x, acc_df, marker="o", label="Data-first")
    plt.plot(x, acc_gf, marker="s", label="Geometry-first")
    plt.xticks(x, corruptions, rotation=20)
    plt.ylabel("Accuracy")
    plt.xlabel("Corruption")
    plt.ylim(0.0, 1.0)
    plt.title(f"Robustness vs corruption (label fraction={frac:.2f})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, format="pdf")
    plt.close()
    print(f"[VIS] Saved robustness plot to {out_path}")


def plot_geometry_histograms(
    geom_rows: List[Dict],
    frac: float,
    out_dir: str
):
    df = pd.DataFrame(geom_rows)
    df_frac = df[df["label_fraction"] == frac]

    dims_df = df_frac[df_frac["method"] == "data_first"]["intrinsic_dim"].values
    dims_gf = df_frac[df_frac["method"] == "geom_first"]["intrinsic_dim"].values

    trust_df = df_frac[df_frac["method"] == "data_first"]["trustworthiness"].values
    trust_gf = df_frac[df_frac["method"] == "geom_first"]["trustworthiness"].values

    plt.figure(figsize=(6, 4))
    plt.bar(["DF", "GF"], [dims_df.mean(), dims_gf.mean()])
    plt.ylabel("Intrinsic dimension (estimate)")
    plt.title(f"Intrinsic dimension (label fraction={frac:.2f})")
    plt.tight_layout()
    path_dim = os.path.join(out_dir, f"geom_intrinsic_dim_frac{int(frac*100)}.pdf")
    plt.savefig(path_dim, dpi=200, format="pdf")
    plt.close()
    print(f"[VIS] Saved intrinsic dimension plot to {path_dim}")

    plt.figure(figsize=(6, 4))
    plt.bar(["DF", "GF"], [trust_df.mean(), trust_gf.mean()])
    plt.ylabel("Trustworthiness (X -> Z)")
    plt.title(f"Trustworthiness (label fraction={frac:.2f})")
    plt.ylim(0.0, 1.0)
    plt.tight_layout()
    path_tw = os.path.join(out_dir, f"geom_trustworthiness_frac{int(frac*100)}.pdf")
    plt.savefig(path_tw, dpi=200, format="pdf")
    plt.close()
    print(f"[VIS] Saved trustworthiness plot to {path_tw}")


def main():
    set_seed(123)
    cfg = ExtraConfig()

    out_dir = os.path.join("results", "learning_law_extra")
    ensure_dir(out_dir)

    print("[DATA] Loading CIFAR-10...")
    train_main, val_set, test_clean_ds, val_loader, test_loader_clean = make_cifar10_splits(
        batch_size=cfg.batch_size
    )
    full_geom_loader = DataLoader(train_main, batch_size=cfg.batch_size, shuffle=True)

    print("\n[STAGE 1] Geometry-first pretraining (V-GIB style)...")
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

    pd.DataFrame(geom_hist).to_csv(
        os.path.join(out_dir, "geom_pretrain_history.csv"),
        index=False
    )

    # Stage 2: robustness and geometry metrics over label fractions
    robustness_rows: List[Dict] = []
    geometry_rows: List[Dict] = []

    for frac in cfg.label_fractions:
        print(f"\n[STAGE 2] Label fraction = {frac:.3f}")
        labeled_idx = subsample_labeled_indices(train_main, fraction=frac, per_class=True)
        labeled_ds = Subset(train_main, labeled_idx)
        labeled_loader = DataLoader(labeled_ds, batch_size=cfg.batch_size, shuffle=True)

        # Data-first baseline
        encoder_df = ConvEncoder(z_dim=cfg.z_dim).to(DEVICE)
        head_df = LinearHead(z_dim=cfg.z_dim, num_classes=10).to(DEVICE)

        df_hist = train_data_first(
            encoder_df, head_df,
            labeled_loader, val_loader,
            epochs=cfg.data_first_epochs, lr=cfg.df_lr
        )
        _, df_test_acc_clean = evaluate_encoder_head(encoder_df, head_df, test_loader_clean)

        # Geometry-first calibration (using pretrained encoder_geom)
        encoder_gf = ConvEncoder(z_dim=cfg.z_dim).to(DEVICE)
        encoder_gf.load_state_dict(encoder_geom.state_dict())
        head_gf = LinearHead(z_dim=cfg.z_dim, num_classes=10).to(DEVICE)

        gf_hist = train_geom_first_calibration(
            encoder_gf, head_gf,
            labeled_loader, val_loader,
            epochs=cfg.calib_epochs, lr=cfg.calib_lr,
            lambda_geom=cfg.lambda_calib_geom
        )
        _, gf_test_acc_clean = evaluate_encoder_head(encoder_gf, head_gf, test_loader_clean)

        # Robustness: evaluate on each corruption
        for corr in cfg.corruptions:
            test_loader_corr = make_corrupted_test_loader(
                corruption=corr,
                batch_size=cfg.batch_size
            )
            _, df_acc_corr = evaluate_encoder_head(encoder_df, head_df, test_loader_corr)
            _, gf_acc_corr = evaluate_encoder_head(encoder_gf, head_gf, test_loader_corr)

            robustness_rows.append({
                "label_fraction": frac,
                "corruption": corr,
                "acc_data_first": df_acc_corr,
                "acc_geom_first": gf_acc_corr,
            })

        # Geometry metrics on clean test embeddings
        geom_df = compute_geometry_metrics(encoder_df, test_loader_clean, max_samples=2000)
        geom_gf = compute_geometry_metrics(encoder_gf, test_loader_clean, max_samples=2000)

        geometry_rows.append({
            "label_fraction": frac,
            "method": "data_first",
            **geom_df,
        })
        geometry_rows.append({
            "label_fraction": frac,
            "method": "geom_first",
            **geom_gf,
        })

        # Plots for this fraction
        plot_accuracy_vs_corruption(
            metrics_rows=robustness_rows,
            frac=frac,
            corruptions=list(cfg.corruptions),
            out_path=os.path.join(out_dir, f"acc_vs_corruption_frac{int(frac*100)}.pdf")
        )
        plot_geometry_histograms(
            geom_rows=geometry_rows,
            frac=frac,
            out_dir=out_dir
        )

    # Save aggregated CSVs
    save_csv(robustness_rows, os.path.join(out_dir, "metrics_robustness.csv"))
    save_csv(geometry_rows, os.path.join(out_dir, "metrics_geometry.csv"))


if __name__ == "__main__":
    main()
