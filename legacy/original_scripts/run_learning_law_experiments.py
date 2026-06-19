#!/usr/bin/env python3
"""
run_learning_law_experiments.py

Validation for the Learning Law:
- Experiment 1: Synthetic manifold (two moons in high-D)
- Experiment 2: CIFAR-10 low-data

Each experiment compares:
  (A) Data-first supervised baseline
  (B) Geometry-first: unsupervised geometry phase + supervised calibration

Outputs:
  - CSV metrics in results/exp*/metrics_*.csv
  - PNG figures (embeddings, reconstructions) in results/exp*/
"""

import os
import time
import math
import random
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split

from sklearn.datasets import make_moons
from sklearn.manifold import TSNE

# For CIFAR
import torchvision
import torchvision.transforms as T


# -----------------------------
# Utils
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


def save_metrics_csv(metrics: List[Dict], out_path: str):
    df = pd.DataFrame(metrics)
    df.to_csv(out_path, index=False)
    print(f"[INFO] Saved metrics to {out_path}")


# -----------------------------
# Models
# -----------------------------

class MLPEncoder(nn.Module):
    """Simple MLP encoder for synthetic experiment."""
    def __init__(self, in_dim=10, hidden=64, z_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, z_dim)
        )

    def forward(self, x):
        return self.net(x)


class MLPDecoder(nn.Module):
    """Simple decoder for autoencoder on synthetic experiment."""
    def __init__(self, z_dim=2, hidden=64, out_dim=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim)
        )

    def forward(self, z):
        return self.net(z)


class LinearHead(nn.Module):
    """Linear classifier head."""
    def __init__(self, z_dim, num_classes):
        super().__init__()
        self.fc = nn.Linear(z_dim, num_classes)

    def forward(self, z):
        return self.fc(z)


class ConvEncoder(nn.Module):
    """Small conv encoder for CIFAR-10."""
    def __init__(self, z_dim=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),  # 32x32
            nn.ReLU(),
            nn.MaxPool2d(2),                 # 16x16
            nn.Conv2d(32, 64, 3, padding=1), # 16x16
            nn.ReLU(),
            nn.MaxPool2d(2),                 # 8x8
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),    # 1x1
        )
        self.fc = nn.Linear(128, z_dim)

    def forward(self, x):
        h = self.conv(x)
        h = h.view(h.size(0), -1)
        z = self.fc(h)
        return z


class ConvDecoder(nn.Module):
    """Small conv decoder for CIFAR-10 autoencoder."""
    def __init__(self, z_dim=128):
        super().__init__()
        self.fc = nn.Linear(z_dim, 128)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),  # 2x2
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),   # 4x4
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),   # 8x8
            nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 8, stride=4, padding=2),    # 32x32
            nn.Sigmoid()
        )

    def forward(self, z):
        h = self.fc(z)
        h = h.view(h.size(0), 128, 1, 1)
        x_rec = self.deconv(h)
        return x_rec


# -----------------------------
# Geometry loss (graph smoothness)
# -----------------------------

def pairwise_distances(x: torch.Tensor) -> torch.Tensor:
    """Compute pairwise squared Euclidean distances for a batch [B, d]."""
    # x: [B, d]
    x_norm = (x ** 2).sum(dim=1).view(-1, 1)
    dist = x_norm + x_norm.t() - 2.0 * (x @ x.t())
    dist = torch.clamp(dist, min=0.0)
    return dist


def geometry_smoothness_loss(z: torch.Tensor, k: int = 8) -> torch.Tensor:
    """
    Graph smoothness proxy:
      - Build k-NN graph in latent space on the batch
      - Minimize average squared distance between neighbors
    Encourages low curvature / smooth manifold locally.
    """
    with torch.no_grad():
        dist = pairwise_distances(z)  # [B,B]
        knn_idx = torch.argsort(dist, dim=1)[:, 1:k+1]  # skip self
    B, d = z.shape
    diffs = []
    for i in range(B):
        neighbors = z[knn_idx[i]]  # [k,d]
        diff = neighbors - z[i].unsqueeze(0)
        diffs.append((diff ** 2).sum(dim=1))
    diffs = torch.cat(diffs, dim=0)
    return diffs.mean()


# -----------------------------
# Synthetic Dataset
# -----------------------------

class HighDimMoons(Dataset):
    """
    Two-moons in 2D embedded into 10D by random linear map + noise.
    """
    def __init__(self, n_samples=2000, noise=0.1, embed_dim=10):
        X, y = make_moons(n_samples=n_samples, noise=noise)
        X = X.astype(np.float32)
        # Embed to higher dimension
        proj = np.random.randn(2, embed_dim).astype(np.float32)
        X_hd = X @ proj  # [N, embed_dim]
        X_hd += 0.05 * np.random.randn(*X_hd.shape)
        self.X = torch.from_numpy(X_hd)
        self.y = torch.from_numpy(y).long()

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# -----------------------------
# Training helpers
# -----------------------------

def train_autoencoder_geometry(
    encoder: nn.Module,
    decoder: nn.Module,
    loader: DataLoader,
    epochs: int,
    lr: float,
    lambda_geom: float,
    out_every: int = 10,
) -> Dict:
    encoder.train()
    decoder.train()
    opt = optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=lr)
    mse = nn.MSELoss()
    history = {
        "epoch": [],
        "loss_total": [],
        "loss_rec": [],
        "loss_geom": []
    }
    for ep in range(1, epochs + 1):
        tot_loss = rec_loss = geom_loss_val = 0.0
        n_batches = 0
        for xb, _ in loader:
            xb = xb.to(DEVICE)
            opt.zero_grad()
            z = encoder(xb)
            x_rec = decoder(z)
            loss_rec = mse(x_rec, xb)
            loss_geom = geometry_smoothness_loss(z)
            loss = loss_rec + lambda_geom * loss_geom
            loss.backward()
            opt.step()
            tot_loss += loss.item()
            rec_loss += loss_rec.item()
            geom_loss_val += loss_geom.item()
            n_batches += 1
        history["epoch"].append(ep)
        history["loss_total"].append(tot_loss / n_batches)
        history["loss_rec"].append(rec_loss / n_batches)
        history["loss_geom"].append(geom_loss_val / n_batches)
        if ep % out_every == 0 or ep == 1 or ep == epochs:
            print(f"[AE] Epoch {ep}/{epochs}: total={tot_loss/n_batches:.4f}, "
                  f"rec={rec_loss/n_batches:.4f}, geom={geom_loss_val/n_batches:.4f}")
    return history


def train_classifier(
    encoder: nn.Module,
    head: nn.Module,
    loader_train: DataLoader,
    loader_val: DataLoader,
    epochs: int,
    lr: float,
    freeze_encoder: bool = False,
) -> Dict:
    if freeze_encoder:
        for p in encoder.parameters():
            p.requires_grad = False
    encoder.train()
    head.train()
    params = list(head.parameters()) + ([] if freeze_encoder else list(encoder.parameters()))
    opt = optim.Adam(params, lr=lr)
    ce = nn.CrossEntropyLoss()

    history = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": []
    }

    for ep in range(1, epochs + 1):
        # Train
        encoder.train()
        head.train()
        t_loss = 0.0
        t_correct = 0
        t_total = 0
        for xb, yb in loader_train:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            z = encoder(xb)
            logits = head(z)
            loss = ce(logits, yb)
            loss.backward()
            opt.step()
            t_loss += loss.item() * xb.size(0)
            preds = logits.argmax(1)
            t_correct += (preds == yb).sum().item()
            t_total += xb.size(0)
        train_loss = t_loss / t_total
        train_acc = t_correct / t_total

        # Val
        encoder.eval()
        head.eval()
        v_loss = 0.0
        v_correct = 0
        v_total = 0
        with torch.no_grad():
            for xb, yb in loader_val:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                z = encoder(xb)
                logits = head(z)
                loss = ce(logits, yb)
                v_loss += loss.item() * xb.size(0)
                preds = logits.argmax(1)
                v_correct += (preds == yb).sum().item()
                v_total += xb.size(0)
        val_loss = v_loss / v_total
        val_acc = v_correct / v_total

        history["epoch"].append(ep)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"[CLS] Epoch {ep}/{epochs}: train_loss={train_loss:.4f}, "
              f"train_acc={train_acc:.3f}, val_loss={val_loss:.4f}, val_acc={val_acc:.3f}")

    return history


def evaluate_classifier(
    encoder: nn.Module,
    head: nn.Module,
    loader_test: DataLoader
) -> Tuple[float, float]:
    encoder.eval()
    head.eval()
    ce = nn.CrossEntropyLoss()
    t_loss = 0.0
    t_correct = 0
    t_total = 0
    with torch.no_grad():
        for xb, yb in loader_test:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            z = encoder(xb)
            logits = head(z)
            loss = ce(logits, yb)
            t_loss += loss.item() * xb.size(0)
            preds = logits.argmax(1)
            t_correct += (preds == yb).sum().item()
            t_total += xb.size(0)
    return t_loss / t_total, t_correct / t_total


# -----------------------------
# Experiment 1: Synthetic
# -----------------------------

@dataclass
class Exp1Config:
    n_samples: int = 2000
    embed_dim: int = 10
    batch_size: int = 128
    ae_epochs: int = 100
    cls_epochs: int = 200
    ae_lr: float = 1e-3
    cls_lr: float = 1e-3
    lambda_geom: float = 1.0
    label_fractions: Tuple[float, ...] = (0.05, 0.1, 0.2)  # 5%, 10%, 20% labels


def run_experiment1_synthetic(out_dir: str, cfg: Exp1Config):
    ensure_dir(out_dir)
    set_seed(42)

    dataset = HighDimMoons(
        n_samples=cfg.n_samples,
        noise=0.15,
        embed_dim=cfg.embed_dim
    )

    # Train/val/test split
    n_total = len(dataset)
    n_train = int(0.6 * n_total)
    n_val = int(0.2 * n_total)
    n_test = n_total - n_train - n_val
    train_ds, val_ds, test_ds = random_split(dataset, [n_train, n_val, n_test])

    # Full train loader for AE (geometry phase)
    full_train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)

    # AE models
    encoder_geo = MLPEncoder(in_dim=cfg.embed_dim, hidden=64, z_dim=2).to(DEVICE)
    decoder_geo = MLPDecoder(z_dim=2, hidden=64, out_dim=cfg.embed_dim).to(DEVICE)

    # Geometry-first phase
    print("\n[EXP1] Geometry-first autoencoder training...")
    start_t = time.time()
    hist_ae = train_autoencoder_geometry(
        encoder_geo, decoder_geo,
        full_train_loader,
        epochs=cfg.ae_epochs,
        lr=cfg.ae_lr,
        lambda_geom=cfg.lambda_geom
    )
    geo_time = time.time() - start_t

    # Save AE loss curves
    df_ae = pd.DataFrame(hist_ae)
    df_ae.to_csv(os.path.join(out_dir, "ae_history.csv"), index=False)

    # Prepare test loader
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

    metrics_rows = []

    # Loop over different label fractions
    for frac in cfg.label_fractions:
        print(f"\n[EXP1] Label fraction = {frac:.2f}")

        # Build a labeled subset from train_ds
        n_labeled = max(10, int(frac * n_train))
        labeled_indices = np.random.choice(range(n_train), size=n_labeled, replace=False)
        labeled_ds = torch.utils.data.Subset(train_ds, labeled_indices)
        unlabeled_ds = train_ds  # for AE we already used all

        labeled_loader = DataLoader(labeled_ds, batch_size=cfg.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

        # ----------------------------
        # (A) Data-first supervised baseline
        # ----------------------------
        encoder_df = MLPEncoder(in_dim=cfg.embed_dim, hidden=64, z_dim=2).to(DEVICE)
        head_df = LinearHead(z_dim=2, num_classes=2).to(DEVICE)

        print("[EXP1] Data-first supervised training...")
        t0 = time.time()
        hist_df = train_classifier(
            encoder_df, head_df,
            labeled_loader, val_loader,
            epochs=cfg.cls_epochs,
            lr=cfg.cls_lr,
            freeze_encoder=False
        )
        df_time = time.time() - t0
        df_train_loss = hist_df["train_loss"][-1]
        df_train_acc = hist_df["train_acc"][-1]
        df_val_loss = hist_df["val_loss"][-1]
        df_val_acc = hist_df["val_acc"][-1]
        df_test_loss, df_test_acc = evaluate_classifier(encoder_df, head_df, test_loader)

        # ----------------------------
        # (B) Geometry-first: freeze encoder_geo, train head
        # ----------------------------
        # Clone encoder_geo state into a fresh model (so each frac uses same pretraining)
        encoder_ff = MLPEncoder(in_dim=cfg.embed_dim, hidden=64, z_dim=2).to(DEVICE)
        encoder_ff.load_state_dict(encoder_geo.state_dict())
        head_ff = LinearHead(z_dim=2, num_classes=2).to(DEVICE)

        print("[EXP1] Geometry-first supervised calibration...")
        t1 = time.time()
        hist_ff = train_classifier(
            encoder_ff, head_ff,
            labeled_loader, val_loader,
            epochs=cfg.cls_epochs,
            lr=cfg.cls_lr,
            freeze_encoder=True
        )
        ff_time = time.time() - t1
        ff_train_loss = hist_ff["train_loss"][-1]
        ff_train_acc = hist_ff["train_acc"][-1]
        ff_val_loss = hist_ff["val_loss"][-1]
        ff_val_acc = hist_ff["val_acc"][-1]
        ff_test_loss, ff_test_acc = evaluate_classifier(encoder_ff, head_ff, test_loader)

        metrics_rows.append({
            "label_fraction": frac,
            "n_labeled": n_labeled,
            "geo_pretrain_time": geo_time,
            "df_total_time": df_time,
            "ff_total_time": ff_time,
            "df_train_loss": df_train_loss,
            "df_train_acc": df_train_acc,
            "df_val_loss": df_val_loss,
            "df_val_acc": df_val_acc,
            "df_test_loss": df_test_loss,
            "df_test_acc": df_test_acc,
            "ff_train_loss": ff_train_loss,
            "ff_train_acc": ff_train_acc,
            "ff_val_loss": ff_val_loss,
            "ff_val_acc": ff_val_acc,
            "ff_test_loss": ff_test_loss,
            "ff_test_acc": ff_test_acc,
        })

        # ----------------------------
        # Plot latent embeddings (strong visual)
        # ----------------------------
        def collect_latent(encoder_model):
            encoder_model.eval()
            Z_list, Y_list = [], []
            with torch.no_grad():
                for xb, yb in test_loader:
                    xb = xb.to(DEVICE)
                    z = encoder_model(xb)
                    Z_list.append(z.cpu().numpy())
                    Y_list.append(yb.numpy())
            Z = np.concatenate(Z_list, axis=0)
            Y = np.concatenate(Y_list, axis=0)
            return Z, Y

        Z_df, Y_df = collect_latent(encoder_df)
        Z_ff, Y_ff = collect_latent(encoder_ff)

        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        for ax, Z, Y, title in zip(
            axes,
            [Z_df, Z_ff],
            [Y_df, Y_ff],
            ["Data-first latent", "Geometry-first latent"]
        ):
            scatter = ax.scatter(Z[:, 0], Z[:, 1], c=Y, cmap="tab10", s=8, alpha=0.8)
            ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])
        plt.tight_layout()
        fig_path = os.path.join(out_dir, f"latent_frac{int(frac*100)}.png")
        plt.savefig(fig_path, dpi=200)
        plt.close(fig)
        print(f"[EXP1] Saved latent plot to {fig_path}")

    # Save metrics CSV
    save_metrics_csv(metrics_rows, os.path.join(out_dir, "metrics_exp1.csv"))


# -----------------------------
# Experiment 2: CIFAR-10
# -----------------------------

@dataclass
class Exp2Config:
    batch_size: int = 128
    ae_epochs: int = 100
    cls_epochs: int = 100
    ae_lr: float = 1e-3
    cls_lr: float = 1e-3
    lambda_geom: float = 0.5
    z_dim: int = 128
    label_fractions: Tuple[float, ...] = (0.01, 0.05)  # 1%, 5% labels


def make_cifar_dataloaders(batch_size: int):
    transform = T.Compose([
        T.ToTensor(),
    ])
    train_set = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform
    )
    test_set = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform
    )

    # Split a validation set
    n_train = len(train_set)
    n_val = int(0.1 * n_train)
    n_train_main = n_train - n_val
    train_main, val_set = random_split(train_set, [n_train_main, n_val])

    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    return train_main, val_set, test_set, val_loader, test_loader


def subsample_labeled_indices(train_set: Dataset, fraction: float, per_class: bool = True) -> List[int]:
    """
    Subsample indices from train_set according to fraction.
    If per_class=True, keep class balance as much as possible.
    """
    if not per_class:
        n = len(train_set)
        k = max(10, int(fraction * n))
        return np.random.choice(range(n), size=k, replace=False).tolist()

    # Per-class sampling
    labels = []
    for i in range(len(train_set)):
        _, y = train_set[i]
        labels.append(y)
    labels = np.array(labels)
    num_classes = len(np.unique(labels))

    idx_per_class = {c: np.where(labels == c)[0] for c in range(num_classes)}
    n_total = len(train_set)
    k_total = max(10 * num_classes, int(fraction * n_total))
    k_per_class = max(1, k_total // num_classes)

    chosen_indices = []
    for c in range(num_classes):
        idxs = idx_per_class[c]
        if len(idxs) <= k_per_class:
            chosen_indices.extend(idxs.tolist())
        else:
            chosen_indices.extend(
                np.random.choice(idxs, size=k_per_class, replace=False).tolist()
            )
    return chosen_indices


def run_experiment2_cifar(out_dir: str, cfg: Exp2Config):
    ensure_dir(out_dir)
    set_seed(123)

    train_main, val_set, test_set, val_loader, test_loader = make_cifar_dataloaders(cfg.batch_size)

    # Unsupervised loader uses all train_main
    ae_loader = DataLoader(train_main, batch_size=cfg.batch_size, shuffle=True)

    # AE models
    encoder_geo = ConvEncoder(z_dim=cfg.z_dim).to(DEVICE)
    decoder_geo = ConvDecoder(z_dim=cfg.z_dim).to(DEVICE)

    # Geometry-first autoencoder
    print("\n[EXP2] Geometry-first autoencoder training on CIFAR-10...")
    start_t = time.time()
    hist_ae = train_autoencoder_geometry(
        encoder_geo, decoder_geo,
        ae_loader,
        epochs=cfg.ae_epochs,
        lr=cfg.ae_lr,
        lambda_geom=cfg.lambda_geom
    )
    geo_time = time.time() - start_t
    df_ae = pd.DataFrame(hist_ae)
    df_ae.to_csv(os.path.join(out_dir, "ae_history.csv"), index=False)

    metrics_rows = []

    for frac in cfg.label_fractions:
        print(f"\n[EXP2] Label fraction = {frac:.3f}")

        labeled_idx = subsample_labeled_indices(train_main, fraction=frac, per_class=True)
        labeled_ds = torch.utils.data.Subset(train_main, labeled_idx)

        labeled_loader = DataLoader(labeled_ds, batch_size=cfg.batch_size, shuffle=True)

        # ----------------------------
        # (A) Data-first supervised baseline
        # ----------------------------
        encoder_df = ConvEncoder(z_dim=cfg.z_dim).to(DEVICE)
        head_df = LinearHead(z_dim=cfg.z_dim, num_classes=10).to(DEVICE)

        print("[EXP2] Data-first supervised training...")
        t0 = time.time()
        hist_df = train_classifier(
            encoder_df, head_df,
            labeled_loader, val_loader,
            epochs=cfg.cls_epochs,
            lr=cfg.cls_lr,
            freeze_encoder=False
        )
        df_time = time.time() - t0
        df_train_acc = hist_df["train_acc"][-1]
        df_val_acc = hist_df["val_acc"][-1]
        df_test_loss, df_test_acc = evaluate_classifier(encoder_df, head_df, test_loader)

        # ----------------------------
        # (B) Geometry-first: freeze encoder_geo, train head
        # ----------------------------
        encoder_ff = ConvEncoder(z_dim=cfg.z_dim).to(DEVICE)
        encoder_ff.load_state_dict(encoder_geo.state_dict())
        head_ff = LinearHead(z_dim=cfg.z_dim, num_classes=10).to(DEVICE)

        print("[EXP2] Geometry-first supervised calibration...")
        t1 = time.time()
        hist_ff = train_classifier(
            encoder_ff, head_ff,
            labeled_loader, val_loader,
            epochs=cfg.cls_epochs,
            lr=cfg.cls_lr,
            freeze_encoder=True
        )
        ff_time = time.time() - t1
        ff_train_acc = hist_ff["train_acc"][-1]
        ff_val_acc = hist_ff["val_acc"][-1]
        ff_test_loss, ff_test_acc = evaluate_classifier(encoder_ff, head_ff, test_loader)

        n_train = len(train_main)
        n_labeled = len(labeled_idx)

        metrics_rows.append({
            "label_fraction": frac,
            "n_labeled": n_labeled,
            "n_train_total": n_train,
            "geo_pretrain_time": geo_time,
            "df_total_time": df_time,
            "ff_total_time": ff_time,
            "df_train_acc": df_train_acc,
            "df_val_acc": df_val_acc,
            "df_test_loss": df_test_loss,
            "df_test_acc": df_test_acc,
            "ff_train_acc": ff_train_acc,
            "ff_val_acc": ff_val_acc,
            "ff_test_loss": ff_test_loss,
            "ff_test_acc": ff_test_acc,
        })

        # ----------------------------
        # Strong visual: t-SNE of latent codes
        # ----------------------------
        def collect_latent_cifar(encoder_model, max_samples=2000):
            encoder_model.eval()
            Z_list, Y_list = [], []
            count = 0
            with torch.no_grad():
                for xb, yb in test_loader:
                    xb = xb.to(DEVICE)
                    z = encoder_model(xb)
                    Z_list.append(z.cpu().numpy())
                    Y_list.append(yb.numpy())
                    count += xb.size(0)
                    if count >= max_samples:
                        break
            Z = np.concatenate(Z_list, axis=0)
            Y = np.concatenate(Y_list, axis=0)
            return Z, Y

        Z_df, Y_df = collect_latent_cifar(encoder_df)
        Z_ff, Y_ff = collect_latent_cifar(encoder_ff)

        # t-SNE to 2D
        print("[EXP2] Computing t-SNE for embeddings...")
        tsne = TSNE(n_components=2, perplexity=30, learning_rate="auto", init="random")
        Z_df_2d = tsne.fit_transform(Z_df)
        Z_ff_2d = tsne.fit_transform(Z_ff)

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, Z, Y, title in zip(
            axes,
            [Z_df_2d, Z_ff_2d],
            [Y_df, Y_ff],
            ["Data-first latent t-SNE", "Geometry-first latent t-SNE"]
        ):
            scatter = ax.scatter(Z[:, 0], Z[:, 1], c=Y, cmap="tab10", s=3, alpha=0.7)
            ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])
        plt.tight_layout()
        fig_path = os.path.join(out_dir, f"cifar_tsne_frac{int(frac*100)}.png")
        plt.savefig(fig_path, dpi=200)
        plt.close(fig)
        print(f"[EXP2] Saved t-SNE plot to {fig_path}")

        # ----------------------------
        # Strong visual: reconstructions (geometry-first)
        # ----------------------------
        encoder_geo.eval()
        decoder_geo.eval()
        xb, _ = next(iter(test_loader))
        xb = xb.to(DEVICE)[:8]
        with torch.no_grad():
            z = encoder_geo(xb)
            x_rec = decoder_geo(z)
        # Original vs reconstructed grid
        def make_grid(tensor_batch):
            # tensor [B,3,H,W] in [0,1]
            b, c, h, w = tensor_batch.shape
            grid = torch.zeros(c, h, b * w)
            for i in range(b):
                grid[:, :, i*w:(i+1)*w] = tensor_batch[i]
            return grid

        orig_grid = make_grid(xb.cpu())
        rec_grid = make_grid(x_rec.cpu())

        fig, axes = plt.subplots(2, 1, figsize=(8, 4))
        axes[0].imshow(np.transpose(orig_grid.numpy(), (1, 2, 0)))
        axes[0].set_title("Original (CIFAR-10)")
        axes[0].axis("off")
        axes[1].imshow(np.transpose(rec_grid.numpy(), (1, 2, 0)))
        axes[1].set_title("Geometry-first reconstruction")
        axes[1].axis("off")
        plt.tight_layout()
        recon_path = os.path.join(out_dir, f"cifar_recon_frac{int(frac*100)}.png")
        plt.savefig(recon_path, dpi=200)
        plt.close(fig)
        print(f"[EXP2] Saved reconstruction plot to {recon_path}")

    # Save metrics CSV
    save_metrics_csv(metrics_rows, os.path.join(out_dir, "metrics_exp2.csv"))


# -----------------------------
# Main
# -----------------------------

if __name__ == "__main__":
    base_dir = "results"
    ensure_dir(base_dir)

    # Experiment 1: synthetic manifold
    exp1_dir = os.path.join(base_dir, "exp1_synthetic")
    run_experiment1_synthetic(exp1_dir, Exp1Config())

    # Experiment 2: CIFAR-10 low-data
    exp2_dir = os.path.join(base_dir, "exp2_cifar")
    run_experiment2_cifar(exp2_dir, Exp2Config())
