#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Complete five-dataset validation for the form--law / geometry-first paper.

Datasets:
  1. CIFAR-10
  2. FashionMNIST
  3. PCAM
  4. Breast Cancer
  5. Covertype

Methods:
  DF             : data-first ERM on the labeled subset.
  GF-full        : unlabeled geometry-first pretraining + linear calibration.
  GF-no-smooth   : same as GF-full, but without local-smoothness term.
  GF-no-dim      : same as GF-full, but without intrinsic-dimension penalty.

Outputs:
  out_root/
    summary_all_datasets.csv
    <dataset>/
      metrics_per_run.csv
      geometry_per_run.csv
      summary_by_method_fraction.csv
      config.json
      seed_<seed>/
        curves_*.csv
        latent_pca_*.png
        confusion_*.png
        predictions_*.csv

Important:
  - Geometry pretraining is label-free. Labels are ignored in the pretraining stage.
  - Calibration uses only the chosen labeled fraction.
  - For tabular datasets, Breast Cancer uses sklearn's built-in dataset.
  - Covertype uses sklearn.fetch_covtype. If not already cached locally, use --download.
  - PCAM supports:
      a) torchvision.datasets.PCAM if available
      b) ImageFolder format under data_root/pcam/train and data_root/pcam/test
      c) HDF5 files with names like camelyonpatch_level_2_split_train_x.h5 and *_y.h5

Example one-line command:
python form_law_complete_validation.py --data-root "C:\Users\DELL\Desktop\Papers\Geom_ML\Geom_ML\data" --out-root "C:\Users\DELL\Desktop\Papers\Geom_ML\Geom_ML\runs\form_law_validation_5datasets" --datasets cifar10 fashionmnist pcam breast_cancer covertype --label-fracs 0.01 0.05 0.10 --seeds 13 29 47 --download 0

For a quick smoke test:
python form_law_complete_validation.py --data-root "C:\Users\DELL\Desktop\Papers\Geom_ML\Geom_ML\data" --out-root ".\smoke_form_law_validation" --datasets fashionmnist breast_cancer --label-fracs 0.05 --seeds 13 --pretrain-epochs 2 --calib-epochs 2 --df-epochs 2 --max-train-samples 2000 --max-test-samples 1000 --download 0
"""

import argparse
import json
import math
import os
import random
import tarfile
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer, fetch_covtype
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import trustworthiness

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset, TensorDataset

try:
    import torchvision
    import torchvision.transforms as T
    from torchvision.datasets import CIFAR10, FashionMNIST, ImageFolder
except Exception as e:
    torchvision = None
    T = None
    CIFAR10 = None
    FashionMNIST = None
    ImageFolder = None

try:
    import h5py
except Exception:
    h5py = None


# -----------------------------
# Config
# -----------------------------

@dataclass
class Config:
    data_root: str
    out_root: str
    datasets: List[str]
    label_fracs: List[float]
    seeds: List[int]
    download: int = 0

    image_size: int = 32
    batch_size: int = 128
    eval_batch_size: int = 256
    z_dim: int = 64

    pretrain_epochs: int = 40
    calib_epochs: int = 80
    df_epochs: int = 80

    lr_pretrain: float = 1e-3
    lr_calib: float = 1e-3
    lr_df: float = 1e-3
    weight_decay: float = 1e-4

    inv_weight: float = 1.0
    smooth_weight: float = 0.25
    dim_weight: float = 0.02
    var_weight: float = 0.10

    knn_smooth_k: int = 5
    max_train_samples: int = 20000
    max_unlabeled_samples: int = 30000
    max_test_samples: int = 10000
    max_diag_samples: int = 2500

    num_workers: int = 0
    device: str = "auto"

    save_tsne: int = 0
    finetune_encoder: int = 0
    patience: int = 20


# -----------------------------
# Utilities
# -----------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def maybe_extract_cifar(data_root: Path) -> None:
    tar_path = data_root / "cifar-10-python.tar.gz"
    extracted = data_root / "cifar-10-batches-py"
    if tar_path.exists() and not extracted.exists():
        print(f"[INFO] Extracting {tar_path} ...")
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(path=data_root)


def stratified_subset_indices(labels: np.ndarray, frac: float, seed: int, min_per_class: int = 1) -> np.ndarray:
    labels = np.asarray(labels)
    n = len(labels)
    classes = np.unique(labels)
    selected = []
    rng = np.random.default_rng(seed)

    for c in classes:
        idx = np.where(labels == c)[0]
        k = max(min_per_class, int(round(frac * len(idx))))
        k = min(k, len(idx))
        selected.extend(rng.choice(idx, size=k, replace=False).tolist())

    selected = np.array(selected, dtype=int)
    rng.shuffle(selected)
    return selected


def stratified_train_val_split(labels: np.ndarray, val_frac: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2 or len(labels) < 10:
        idx = np.arange(len(labels))
        rng = np.random.default_rng(seed)
        rng.shuffle(idx)
        cut = max(1, int((1.0 - val_frac) * len(idx)))
        return idx[:cut], idx[cut:]

    try:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
        train_idx, val_idx = next(sss.split(np.zeros(len(labels)), labels))
        return train_idx, val_idx
    except Exception:
        idx = np.arange(len(labels))
        rng = np.random.default_rng(seed)
        rng.shuffle(idx)
        cut = max(1, int((1.0 - val_frac) * len(idx)))
        return idx[:cut], idx[cut:]


def limit_dataset_indices(labels: np.ndarray, max_samples: int, seed: int) -> np.ndarray:
    labels = np.asarray(labels)
    n = len(labels)
    if max_samples <= 0 or n <= max_samples:
        return np.arange(n)
    frac = max_samples / n
    return stratified_subset_indices(labels, frac=frac, seed=seed, min_per_class=1)[:max_samples]


def get_labels_from_torch_dataset(ds: Dataset) -> np.ndarray:
    # torchvision datasets usually expose targets.
    if hasattr(ds, "targets"):
        y = ds.targets
        if isinstance(y, torch.Tensor):
            y = y.cpu().numpy()
        return np.asarray(y)
    if hasattr(ds, "labels"):
        y = ds.labels
        if isinstance(y, torch.Tensor):
            y = y.cpu().numpy()
        return np.asarray(y)

    # Fallback: iterate once.
    labels = []
    for i in range(len(ds)):
        item = ds[i]
        labels.append(int(item[1]))
    return np.asarray(labels)


# -----------------------------
# Datasets
# -----------------------------

class TwoViewDataset(Dataset):
    """Returns two stochastic views for geometry pretraining."""
    def __init__(self, base_ds: Dataset, transform_view=None, tabular_noise_std: float = 0.03):
        self.base_ds = base_ds
        self.transform_view = transform_view
        self.tabular_noise_std = tabular_noise_std

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx):
        x, y = self.base_ds[idx]
        if isinstance(x, torch.Tensor) and x.ndim == 1:
            x1 = x + self.tabular_noise_std * torch.randn_like(x)
            x2 = x + self.tabular_noise_std * torch.randn_like(x)
            return x1.float(), x2.float(), int(y)
        if self.transform_view is not None:
            # base x is already tensor if base transform was applied.
            # For simplicity, augment tensor directly.
            x1 = self.transform_view(x)
            x2 = self.transform_view(x)
            return x1.float(), x2.float(), int(y)
        return x.float(), x.float(), int(y)


class PcamH5Dataset(Dataset):
    def __init__(self, root: Path, split: str, transform=None):
        if h5py is None:
            raise RuntimeError("h5py is required for HDF5 PCAM loading but is not installed.")
        self.root = Path(root)
        self.split = split
        self.transform = transform
        candidates_x = [
            self.root / f"camelyonpatch_level_2_split_{split}_x.h5",
            self.root / f"{split}_x.h5",
            self.root / f"pcam_{split}_x.h5",
        ]
        candidates_y = [
            self.root / f"camelyonpatch_level_2_split_{split}_y.h5",
            self.root / f"{split}_y.h5",
            self.root / f"pcam_{split}_y.h5",
        ]
        self.x_path = next((p for p in candidates_x if p.exists()), None)
        self.y_path = next((p for p in candidates_y if p.exists()), None)
        if self.x_path is None or self.y_path is None:
            raise FileNotFoundError(f"Could not find PCAM HDF5 files for split={split} in {root}")

        self.x_file = h5py.File(self.x_path, "r")
        self.y_file = h5py.File(self.y_path, "r")
        self.x_key = list(self.x_file.keys())[0]
        self.y_key = list(self.y_file.keys())[0]
        self.targets = np.asarray(self.y_file[self.y_key]).reshape(-1).astype(int)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        arr = self.x_file[self.x_key][idx]
        y = int(self.targets[idx])
        # PCAM often stores uint8 RGB images H,W,C.
        if arr.ndim == 3 and arr.shape[-1] in (1, 3):
            img = arr
        elif arr.ndim == 3 and arr.shape[0] in (1, 3):
            img = np.transpose(arr, (1, 2, 0))
        else:
            img = arr
        from PIL import Image
        img = Image.fromarray(img.astype(np.uint8))
        if self.transform is not None:
            img = self.transform(img)
        return img, y


def build_image_transforms(image_size: int, dataset: str):
    if T is None:
        raise RuntimeError("torchvision is required for image datasets.")

    if dataset == "fashionmnist":
        mean, std = (0.2860,), (0.3530,)
        base = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
        aug = T.Compose([
            T.RandomCrop(image_size, padding=4),
            T.RandomHorizontalFlip(),
        ])
    else:
        mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
        base = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
        aug = T.Compose([
            T.RandomCrop(image_size, padding=4),
            T.RandomHorizontalFlip(),
        ])
    return base, aug


def load_image_dataset(name: str, cfg: Config):
    if torchvision is None:
        raise RuntimeError("torchvision is required for image datasets.")

    data_root = Path(cfg.data_root)
    download = bool(cfg.download)

    if name == "cifar10":
        maybe_extract_cifar(data_root)
        base_transform, aug = build_image_transforms(cfg.image_size, "cifar10")
        train_ds = CIFAR10(root=str(data_root), train=True, transform=base_transform, download=download)
        test_ds = CIFAR10(root=str(data_root), train=False, transform=base_transform, download=download)
        num_classes = 10
        in_channels = 3
        task = "multiclass"
        return train_ds, test_ds, aug, num_classes, in_channels, task

    if name == "fashionmnist":
        base_transform, aug = build_image_transforms(cfg.image_size, "fashionmnist")
        train_ds = FashionMNIST(root=str(data_root), train=True, transform=base_transform, download=download)
        test_ds = FashionMNIST(root=str(data_root), train=False, transform=base_transform, download=download)
        num_classes = 10
        in_channels = 1
        task = "multiclass"
        return train_ds, test_ds, aug, num_classes, in_channels, task

    if name == "pcam":
        base_transform, aug = build_image_transforms(cfg.image_size, "pcam")
        pcam_root = data_root / "pcam"

        # Option 1: torchvision PCAM
        if hasattr(torchvision.datasets, "PCAM"):
            try:
                train_ds = torchvision.datasets.PCAM(root=str(data_root), split="train", transform=base_transform, download=download)
                test_ds = torchvision.datasets.PCAM(root=str(data_root), split="test", transform=base_transform, download=download)
                return train_ds, test_ds, aug, 2, 3, "binary"
            except Exception as e:
                print(f"[WARN] torchvision PCAM failed: {e}")

        # Option 2: ImageFolder layout.
        train_folder = pcam_root / "train"
        test_folder = pcam_root / "test"
        val_folder = pcam_root / "valid"
        if ImageFolder is not None and train_folder.exists() and (test_folder.exists() or val_folder.exists()):
            train_ds = ImageFolder(str(train_folder), transform=base_transform)
            test_ds = ImageFolder(str(test_folder if test_folder.exists() else val_folder), transform=base_transform)
            return train_ds, test_ds, aug, len(train_ds.classes), 3, "binary"

        # Option 3: HDF5 PCAM.
        try:
            train_ds = PcamH5Dataset(pcam_root, "train", transform=base_transform)
            try:
                test_ds = PcamH5Dataset(pcam_root, "test", transform=base_transform)
            except Exception:
                test_ds = PcamH5Dataset(pcam_root, "valid", transform=base_transform)
            return train_ds, test_ds, aug, 2, 3, "binary"
        except Exception as e:
            raise RuntimeError(
                "Could not load PCAM. Expected torchvision PCAM, ImageFolder under data/pcam/train,test, "
                "or HDF5 files under data/pcam. Original error: " + str(e)
            )

    raise ValueError(f"Unknown image dataset: {name}")


def load_tabular_dataset(name: str, cfg: Config, seed: int):
    data_root = Path(cfg.data_root)
    if name == "breast_cancer":
        data = load_breast_cancer()
        X = data.data.astype(np.float32)
        y = data.target.astype(int)
        num_classes = 2
        task = "binary"
    elif name == "covertype":
        X, y = fetch_covtype(
            data_home=str(data_root / "sklearn_cache"),
            download_if_missing=bool(cfg.download),
            return_X_y=True,
            as_frame=False,
        )
        X = X.astype(np.float32)
        y = y.astype(int) - 1
        num_classes = len(np.unique(y))
        task = "multiclass"
    else:
        raise ValueError(name)

    # Optional global limit before split to keep runs manageable.
    if cfg.max_train_samples > 0 and len(y) > (cfg.max_train_samples + cfg.max_test_samples):
        idx = limit_dataset_indices(y, cfg.max_train_samples + cfg.max_test_samples, seed)
        X, y = X[idx], y[idx]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).long())
    test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test).long())
    train_ds.targets = y_train
    test_ds.targets = y_test
    in_dim = X_train.shape[1]
    return train_ds, test_ds, None, num_classes, in_dim, task


def load_dataset(name: str, cfg: Config, seed: int):
    image_names = {"cifar10", "fashionmnist", "pcam"}
    tabular_names = {"breast_cancer", "covertype"}
    if name in image_names:
        return load_image_dataset(name, cfg)
    if name in tabular_names:
        return load_tabular_dataset(name, cfg, seed)
    raise ValueError(f"Unknown dataset: {name}")


# -----------------------------
# Models
# -----------------------------

class ImageEncoder(nn.Module):
    def __init__(self, in_channels: int, z_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, z_dim),
        )

    def forward(self, x):
        return self.proj(self.net(x))


class TabularEncoder(nn.Module):
    def __init__(self, in_dim: int, z_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, z_dim),
        )

    def forward(self, x):
        return self.net(x)


class LinearHead(nn.Module):
    def __init__(self, z_dim: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(z_dim, num_classes)

    def forward(self, z):
        return self.fc(z)


class FullModel(nn.Module):
    def __init__(self, encoder: nn.Module, z_dim: int, num_classes: int):
        super().__init__()
        self.encoder = encoder
        self.head = LinearHead(z_dim, num_classes)

    def forward(self, x):
        return self.head(self.encoder(x))


def make_encoder(dataset_name: str, in_shape_or_dim: int, cfg: Config) -> nn.Module:
    if dataset_name in {"cifar10", "fashionmnist", "pcam"}:
        return ImageEncoder(in_channels=in_shape_or_dim, z_dim=cfg.z_dim)
    return TabularEncoder(in_dim=in_shape_or_dim, z_dim=cfg.z_dim)


# -----------------------------
# Losses and diagnostics
# -----------------------------

def participation_ratio(z: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Numerically safe participation-ratio intrinsic dimension."""
    if z.shape[0] < 3:
        return torch.tensor(0.0, device=z.device)

    # Prevent one unstable batch from poisoning the whole run.
    z = torch.nan_to_num(z, nan=0.0, posinf=1e6, neginf=-1e6)
    zc = z - z.mean(dim=0, keepdim=True)

    # Singular values are more stable than eigendecomposition of the covariance.
    try:
        s = torch.linalg.svdvals(zc)
        eig = (s ** 2) / max(1, zc.shape[0] - 1)
        eig = eig.clamp(min=0)
        return (eig.sum() ** 2) / (eig.pow(2).sum() + eps)
    except RuntimeError:
        # Return a finite neutral penalty rather than aborting the experiment.
        return torch.tensor(float(z.shape[1]), device=z.device)


def variance_loss(z: torch.Tensor, gamma: float = 1.0, eps: float = 1e-4) -> torch.Tensor:
    std = torch.sqrt(z.var(dim=0) + eps)
    return torch.mean(F.relu(gamma - std))


def batch_smoothness_loss(x: torch.Tensor, z: torch.Tensor, k: int = 5, eps: float = 1e-8) -> torch.Tensor:
    # Differentiable batch graph smoothness based on raw-space affinities.
    b = x.shape[0]
    if b <= k + 1:
        return torch.tensor(0.0, device=x.device)
    xf = x.reshape(b, -1)
    with torch.no_grad():
        raw_dist = torch.cdist(xf, xf, p=2)
        sigma = torch.median(raw_dist[raw_dist > 0]).clamp(min=eps)
        w = torch.exp(-(raw_dist ** 2) / (2 * sigma ** 2))
        w.fill_diagonal_(0.0)
        # Keep k nearest neighbors by raw distance.
        knn = torch.topk(raw_dist, k=k + 1, largest=False).indices[:, 1:]
        mask = torch.zeros_like(w)
        mask.scatter_(1, knn, 1.0)
        w = w * mask
        w = w / (w.sum() + eps)
    zd = torch.cdist(z, z, p=2).pow(2)
    return (w * zd).sum()


def geometry_pretrain_loss(x1, x2, z1, z2, cfg: Config, variant: str):
    z1n = F.normalize(z1, dim=1)
    z2n = F.normalize(z2, dim=1)
    inv = 2.0 - 2.0 * (z1n * z2n).sum(dim=1).mean()

    smooth = batch_smoothness_loss(x1, z1, k=cfg.knn_smooth_k)
    dim = participation_ratio(z1)
    var = 0.5 * (variance_loss(z1) + variance_loss(z2))

    smooth_w = cfg.smooth_weight if variant != "GF-no-smooth" else 0.0
    dim_w = cfg.dim_weight if variant != "GF-no-dim" else 0.0

    loss = cfg.inv_weight * inv + smooth_w * smooth + dim_w * dim + cfg.var_weight * var
    parts = {
        "inv_loss": float(inv.detach().cpu()),
        "smooth_loss": float(smooth.detach().cpu()),
        "dim_pr": float(dim.detach().cpu()),
        "var_loss": float(var.detach().cpu()),
        "total_loss": float(loss.detach().cpu()),
    }
    return loss, parts


@torch.no_grad()
def extract_embeddings(encoder: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    encoder.eval()
    zs, ys = [], []
    for x, y in loader:
        x = x.to(device)
        z = encoder(x).detach().cpu().numpy()
        zs.append(z)
        ys.append(y.cpu().numpy())
    return np.concatenate(zs, axis=0), np.concatenate(ys, axis=0)


def compute_geometry_diagnostics(z: np.ndarray, y: np.ndarray, x_flat: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Compute diagnostics robustly; never let a diagnostic failure abort a run."""
    out = {}
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y)

    # Drop any non-finite rows before diagnostics.
    finite_mask = np.isfinite(z).all(axis=1)
    if not np.all(finite_mask):
        z = z[finite_mask]
        y = y[finite_mask]
        if x_flat is not None and len(x_flat) == len(finite_mask):
            x_flat = x_flat[finite_mask]

    if len(z) == 0:
        return {
            "intrinsic_dim_pr": np.nan,
            "silhouette": np.nan,
            "trustworthiness": np.nan,
            "linear_sep_acc": np.nan,
            "linear_sep_macro_f1": np.nan,
        }

    # Participation-ratio intrinsic dimension via SVD, which is more stable than eigvalsh(cov).
    try:
        if len(z) > 2:
            zc = z - z.mean(axis=0, keepdims=True)
            s = np.linalg.svd(zc, compute_uv=False)
            eig = np.clip((s ** 2) / max(1, zc.shape[0] - 1), 0, None)
            out["intrinsic_dim_pr"] = float((eig.sum() ** 2) / (np.sum(eig ** 2) + 1e-12))
        else:
            out["intrinsic_dim_pr"] = np.nan
    except Exception:
        out["intrinsic_dim_pr"] = np.nan

    try:
        from sklearn.metrics import silhouette_score
        if len(np.unique(y)) > 1 and len(z) >= 20:
            n = min(len(z), 2000)
            rng = np.random.default_rng(123)
            idx = rng.choice(len(z), size=n, replace=False)
            out["silhouette"] = float(silhouette_score(z[idx], y[idx]))
        else:
            out["silhouette"] = np.nan
    except Exception:
        out["silhouette"] = np.nan

    try:
        if x_flat is not None and len(z) >= 20:
            n = min(len(z), 1000)
            rng = np.random.default_rng(123)
            idx = rng.choice(len(z), size=n, replace=False)
            out["trustworthiness"] = float(trustworthiness(x_flat[idx], z[idx], n_neighbors=10))
        else:
            out["trustworthiness"] = np.nan
    except Exception:
        out["trustworthiness"] = np.nan

    try:
        if len(np.unique(y)) > 1 and len(z) >= 30:
            Xtr, Xte, ytr, yte = train_test_split(z, y, test_size=0.3, stratify=y, random_state=123)
            clf = LogisticRegression(max_iter=1000, n_jobs=None)
            clf.fit(Xtr, ytr)
            pred = clf.predict(Xte)
            out["linear_sep_acc"] = float(accuracy_score(yte, pred))
            out["linear_sep_macro_f1"] = float(f1_score(yte, pred, average="macro"))
        else:
            out["linear_sep_acc"] = np.nan
            out["linear_sep_macro_f1"] = np.nan
    except Exception:
        out["linear_sep_acc"] = np.nan
        out["linear_sep_macro_f1"] = np.nan

    return out


def collect_raw_flat(ds: Dataset, indices: np.ndarray, max_n: int = 1000) -> np.ndarray:
    rng = np.random.default_rng(123)
    indices = np.asarray(indices)
    if len(indices) > max_n:
        indices = rng.choice(indices, size=max_n, replace=False)
    arrs = []
    for idx in indices:
        x, _ = ds[int(idx)]
        if isinstance(x, torch.Tensor):
            arrs.append(x.reshape(-1).numpy())
        else:
            arrs.append(np.asarray(x).reshape(-1))
    return np.stack(arrs, axis=0).astype(np.float32)


# -----------------------------
# Training and evaluation
# -----------------------------

def make_loader(ds, indices=None, batch_size=128, shuffle=False, num_workers=0):
    if indices is not None:
        ds = Subset(ds, list(map(int, indices)))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=torch.cuda.is_available())


def train_df(
    dataset_name: str,
    train_ds: Dataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_ds: Dataset,
    in_shape_or_dim: int,
    num_classes: int,
    cfg: Config,
    device: torch.device,
    out_dir: Path,
):
    encoder = make_encoder(dataset_name, in_shape_or_dim, cfg).to(device)
    model = FullModel(encoder, cfg.z_dim, num_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr_df, weight_decay=cfg.weight_decay)

    train_loader = make_loader(train_ds, train_idx, cfg.batch_size, True, cfg.num_workers)
    val_loader = make_loader(train_ds, val_idx, cfg.eval_batch_size, False, cfg.num_workers) if len(val_idx) > 0 else None
    test_loader = make_loader(test_ds, None, cfg.eval_batch_size, False, cfg.num_workers)

    curves = []
    best_state = None
    best_val = -1.0
    bad = 0

    for epoch in range(1, cfg.df_epochs + 1):
        model.train()
        losses = []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))

        val_metrics = evaluate_model(model, val_loader, device, num_classes) if val_loader is not None else {"acc": np.nan}
        curves.append({"epoch": epoch, "loss": np.mean(losses), "val_acc": val_metrics.get("acc", np.nan)})

        score = val_metrics.get("acc", -np.mean(losses))
        if np.isnan(score):
            score = -np.mean(losses)
        if score > best_val:
            best_val = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    test_metrics, preds_df = evaluate_model(model, test_loader, device, num_classes, return_preds=True)
    pd.DataFrame(curves).to_csv(out_dir / "curves_DF.csv", index=False)
    preds_df.to_csv(out_dir / "predictions_DF.csv", index=False)

    return model.encoder, test_metrics


def pretrain_geometry(
    dataset_name: str,
    train_ds: Dataset,
    unlabeled_idx: np.ndarray,
    aug_transform,
    in_shape_or_dim: int,
    cfg: Config,
    device: torch.device,
    variant: str,
    out_dir: Path,
):
    encoder = make_encoder(dataset_name, in_shape_or_dim, cfg).to(device)
    opt = torch.optim.AdamW(encoder.parameters(), lr=cfg.lr_pretrain, weight_decay=cfg.weight_decay)

    base_subset = Subset(train_ds, list(map(int, unlabeled_idx)))
    two_view = TwoViewDataset(base_subset, transform_view=aug_transform)
    loader = DataLoader(two_view, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available())

    curves = []
    for epoch in range(1, cfg.pretrain_epochs + 1):
        encoder.train()
        accum = []
        for x1, x2, _ in loader:
            x1, x2 = x1.to(device), x2.to(device)
            opt.zero_grad(set_to_none=True)
            z1 = encoder(x1)
            z2 = encoder(x2)
            loss, parts = geometry_pretrain_loss(x1, x2, z1, z2, cfg, variant=variant)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), max_norm=5.0)
            opt.step()
            accum.append(parts)

        mean_parts = pd.DataFrame(accum).mean().to_dict() if accum else {}
        mean_parts["epoch"] = epoch
        curves.append(mean_parts)

    pd.DataFrame(curves).to_csv(out_dir / f"curves_pretrain_{variant}.csv", index=False)
    return encoder


def calibrate_gf(
    encoder: nn.Module,
    train_ds: Dataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_ds: Dataset,
    num_classes: int,
    cfg: Config,
    device: torch.device,
    variant: str,
    out_dir: Path,
):
    head = LinearHead(cfg.z_dim, num_classes).to(device)
    encoder = encoder.to(device)

    if cfg.finetune_encoder:
        params = list(head.parameters()) + list(encoder.parameters())
        for p in encoder.parameters():
            p.requires_grad = True
    else:
        params = list(head.parameters())
        for p in encoder.parameters():
            p.requires_grad = False

    opt = torch.optim.AdamW(params, lr=cfg.lr_calib, weight_decay=cfg.weight_decay)

    train_loader = make_loader(train_ds, train_idx, cfg.batch_size, True, cfg.num_workers)
    val_loader = make_loader(train_ds, val_idx, cfg.eval_batch_size, False, cfg.num_workers) if len(val_idx) > 0 else None
    test_loader = make_loader(test_ds, None, cfg.eval_batch_size, False, cfg.num_workers)

    model = nn.Sequential(encoder, head)

    curves = []
    best_state = None
    best_val = -1.0
    bad = 0

    for epoch in range(1, cfg.calib_epochs + 1):
        model.train()
        losses = []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            z = encoder(x)
            logits = head(z)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))

        val_metrics = evaluate_model(model, val_loader, device, num_classes) if val_loader is not None else {"acc": np.nan}
        curves.append({"epoch": epoch, "loss": np.mean(losses), "val_acc": val_metrics.get("acc", np.nan)})

        score = val_metrics.get("acc", -np.mean(losses))
        if np.isnan(score):
            score = -np.mean(losses)
        if score > best_val:
            best_val = score
            best_state = {
                "encoder": {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()},
                "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
            }
            bad = 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break

    if best_state is not None:
        encoder.load_state_dict(best_state["encoder"])
        head.load_state_dict(best_state["head"])

    test_metrics, preds_df = evaluate_model(model, test_loader, device, num_classes, return_preds=True)
    pd.DataFrame(curves).to_csv(out_dir / f"curves_calib_{variant}.csv", index=False)
    preds_df.to_csv(out_dir / f"predictions_{variant}.csv", index=False)

    return encoder, head, test_metrics


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: Optional[DataLoader], device: torch.device, num_classes: int, return_preds: bool = False):
    if loader is None:
        empty = {"acc": np.nan, "macro_f1": np.nan, "auc": np.nan}
        if return_preds:
            return empty, pd.DataFrame()
        return empty

    model.eval()
    probs_all, y_all, pred_all = [], [], []
    losses = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        probs = F.softmax(logits, dim=1)
        pred = torch.argmax(probs, dim=1)
        losses.append(float(loss.detach().cpu()))
        probs_all.append(probs.detach().cpu().numpy())
        pred_all.append(pred.detach().cpu().numpy())
        y_all.append(y.detach().cpu().numpy())

    y_true = np.concatenate(y_all)
    y_pred = np.concatenate(pred_all)
    probs = np.concatenate(probs_all)

    metrics = {
        "loss": float(np.mean(losses)),
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }

    try:
        if num_classes == 2:
            metrics["auc"] = float(roc_auc_score(y_true, probs[:, 1]))
        else:
            metrics["auc"] = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except Exception:
        metrics["auc"] = np.nan

    if return_preds:
        df = pd.DataFrame({"y_true": y_true, "y_pred": y_pred})
        for c in range(probs.shape[1]):
            df[f"prob_{c}"] = probs[:, c]
        return metrics, df
    return metrics


# -----------------------------
# Plotting
# -----------------------------

def save_confusion(y_true: np.ndarray, y_pred: np.ndarray, path: Path, title: str):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_latent_plot(z: np.ndarray, y: np.ndarray, path: Path, title: str):
    if len(z) < 2:
        return
    n = min(len(z), 2500)
    rng = np.random.default_rng(123)
    idx = rng.choice(len(z), size=n, replace=False) if len(z) > n else np.arange(len(z))
    z_s = z[idx]
    y_s = y[idx]

    pca = PCA(n_components=2, random_state=123)
    xy = pca.fit_transform(z_s)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sc = ax.scatter(xy[:, 0], xy[:, 1], c=y_s, s=8, alpha=0.75)
    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_metric_bar(summary_df: pd.DataFrame, path: Path, title: str):
    if summary_df.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = summary_df["method"].astype(str).tolist()
    vals = summary_df["acc_mean"].values
    errs = summary_df["acc_std"].fillna(0).values
    ax.bar(labels, vals, yerr=errs)
    ax.set_title(title)
    ax.set_ylabel("Test accuracy")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


# -----------------------------
# Main experiment logic
# -----------------------------

def run_one_dataset(dataset_name: str, cfg: Config, device: torch.device) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print(f"\n========== DATASET: {dataset_name} ==========")
    dataset_out = Path(cfg.out_root) / dataset_name
    ensure_dir(dataset_out)
    save_json(asdict(cfg), dataset_out / "config.json")

    all_metrics = []
    all_geom = []

    for seed in cfg.seeds:
        print(f"\n[DATASET={dataset_name}] Seed {seed}")
        set_seed(seed)

        train_ds, test_ds, aug_transform, num_classes, in_shape_or_dim, task = load_dataset(dataset_name, cfg, seed)
        labels_train_full = get_labels_from_torch_dataset(train_ds)
        labels_test_full = get_labels_from_torch_dataset(test_ds)

        train_limit_idx = limit_dataset_indices(labels_train_full, cfg.max_train_samples, seed)
        unlabeled_idx = limit_dataset_indices(labels_train_full, cfg.max_unlabeled_samples, seed + 101)
        test_limit_idx = limit_dataset_indices(labels_test_full, cfg.max_test_samples, seed + 202)

        if len(test_limit_idx) < len(test_ds):
            test_ds_eval = Subset(test_ds, list(map(int, test_limit_idx)))
            # Need labels for Subset via original.
            test_labels_eval = labels_test_full[test_limit_idx]
        else:
            test_ds_eval = test_ds
            test_labels_eval = labels_test_full

        for frac in cfg.label_fracs:
            print(f"[DATASET={dataset_name}] Seed {seed} label fraction {frac}")
            run_out = dataset_out / f"seed_{seed}" / f"frac_{frac:g}"
            ensure_dir(run_out)

            # Labeled subset is sampled only from the train-limited subset.
            train_labels_limited = labels_train_full[train_limit_idx]
            local_labeled = stratified_subset_indices(train_labels_limited, frac=frac, seed=seed, min_per_class=1)
            labeled_idx = train_limit_idx[local_labeled]
            labeled_labels = labels_train_full[labeled_idx]
            local_train, local_val = stratified_train_val_split(labeled_labels, val_frac=0.2, seed=seed)
            train_idx = labeled_idx[local_train]
            val_idx = labeled_idx[local_val]

            # Data-first baseline.
            print("  - Training DF")
            df_encoder, df_metrics = train_df(
                dataset_name, train_ds, train_idx, val_idx, test_ds_eval,
                in_shape_or_dim, num_classes, cfg, device, run_out
            )
            df_metrics.update({
                "dataset": dataset_name, "seed": seed, "label_frac": frac,
                "method": "DF", "num_labeled": len(labeled_idx), "task": task,
            })
            all_metrics.append(df_metrics)

            # DF diagnostics.
            test_loader = make_loader(test_ds_eval, None, cfg.eval_batch_size, False, cfg.num_workers)
            z_df, y_df = extract_embeddings(df_encoder, test_loader, device)
            diag_idx = np.arange(len(y_df))
            if len(diag_idx) > cfg.max_diag_samples:
                rng = np.random.default_rng(seed)
                diag_idx = rng.choice(diag_idx, size=cfg.max_diag_samples, replace=False)
            geom_df = compute_geometry_diagnostics(z_df[diag_idx], y_df[diag_idx])
            geom_df.update({"dataset": dataset_name, "seed": seed, "label_frac": frac, "method": "DF"})
            all_geom.append(geom_df)
            save_latent_plot(z_df, y_df, run_out / "latent_pca_DF.png", f"{dataset_name} DF seed={seed} frac={frac:g}")

            # GF variants.
            for variant in ["GF-full", "GF-no-smooth", "GF-no-dim"]:
                print(f"  - Pretraining/calibrating {variant}")
                gf_encoder = pretrain_geometry(
                    dataset_name, train_ds, unlabeled_idx, aug_transform,
                    in_shape_or_dim, cfg, device, variant, run_out
                )
                gf_encoder, gf_head, gf_metrics = calibrate_gf(
                    gf_encoder, train_ds, train_idx, val_idx, test_ds_eval,
                    num_classes, cfg, device, variant, run_out
                )
                gf_metrics.update({
                    "dataset": dataset_name, "seed": seed, "label_frac": frac,
                    "method": variant, "num_labeled": len(labeled_idx), "task": task,
                })
                all_metrics.append(gf_metrics)

                z_gf, y_gf = extract_embeddings(gf_encoder, test_loader, device)
                diag_idx = np.arange(len(y_gf))
                if len(diag_idx) > cfg.max_diag_samples:
                    rng = np.random.default_rng(seed)
                    diag_idx = rng.choice(diag_idx, size=cfg.max_diag_samples, replace=False)
                geom = compute_geometry_diagnostics(z_gf[diag_idx], y_gf[diag_idx])
                geom.update({"dataset": dataset_name, "seed": seed, "label_frac": frac, "method": variant})
                all_geom.append(geom)
                save_latent_plot(z_gf, y_gf, run_out / f"latent_pca_{variant}.png", f"{dataset_name} {variant} seed={seed} frac={frac:g}")

                # Confusion plot from saved predictions.
                pred_path = run_out / f"predictions_{variant}.csv"
                if pred_path.exists():
                    pdf = pd.read_csv(pred_path)
                    save_confusion(pdf["y_true"].values, pdf["y_pred"].values, run_out / f"confusion_{variant}.png", f"{dataset_name} {variant}")

            # Confusion for DF.
            pred_path = run_out / "predictions_DF.csv"
            if pred_path.exists():
                pdf = pd.read_csv(pred_path)
                save_confusion(pdf["y_true"].values, pdf["y_pred"].values, run_out / "confusion_DF.png", f"{dataset_name} DF")

            # Save incremental dataset-level CSVs.
            pd.DataFrame(all_metrics).to_csv(dataset_out / "metrics_per_run.csv", index=False)
            pd.DataFrame(all_geom).to_csv(dataset_out / "geometry_per_run.csv", index=False)

    metrics_df = pd.DataFrame(all_metrics)
    geom_df = pd.DataFrame(all_geom)

    if not metrics_df.empty:
        summary = (
            metrics_df
            .groupby(["dataset", "label_frac", "method"], as_index=False)
            .agg(
                acc_mean=("acc", "mean"),
                acc_std=("acc", "std"),
                macro_f1_mean=("macro_f1", "mean"),
                macro_f1_std=("macro_f1", "std"),
                auc_mean=("auc", "mean"),
                auc_std=("auc", "std"),
                num_labeled_mean=("num_labeled", "mean"),
            )
        )
        summary.to_csv(dataset_out / "summary_by_method_fraction.csv", index=False)

        for frac in sorted(metrics_df["label_frac"].unique()):
            s = summary[summary["label_frac"] == frac].copy()
            save_metric_bar(s, dataset_out / f"accuracy_summary_frac_{frac:g}.png", f"{dataset_name} test accuracy frac={frac:g}")

    return metrics_df, geom_df


def build_global_summary(out_root: Path):
    metric_files = list(out_root.glob("*/metrics_per_run.csv"))
    geom_files = list(out_root.glob("*/geometry_per_run.csv"))

    if metric_files:
        metrics = pd.concat([pd.read_csv(p) for p in metric_files], ignore_index=True)
        metrics.to_csv(out_root / "metrics_all_runs.csv", index=False)

        summary = (
            metrics
            .groupby(["dataset", "label_frac", "method"], as_index=False)
            .agg(
                acc_mean=("acc", "mean"),
                acc_std=("acc", "std"),
                macro_f1_mean=("macro_f1", "mean"),
                macro_f1_std=("macro_f1", "std"),
                auc_mean=("auc", "mean"),
                auc_std=("auc", "std"),
                num_labeled_mean=("num_labeled", "mean"),
            )
        )
        summary.to_csv(out_root / "summary_all_datasets.csv", index=False)

        # Main-paper style table: DF vs GF-full gains.
        rows = []
        for (dataset, frac), sub in summary.groupby(["dataset", "label_frac"]):
            df_row = sub[sub["method"] == "DF"]
            gf_row = sub[sub["method"] == "GF-full"]
            if len(df_row) and len(gf_row):
                df_acc = float(df_row["acc_mean"].iloc[0])
                gf_acc = float(gf_row["acc_mean"].iloc[0])
                rows.append({
                    "dataset": dataset,
                    "label_frac": frac,
                    "DF_acc": df_acc,
                    "GF_full_acc": gf_acc,
                    "absolute_gain": gf_acc - df_acc,
                    "relative_gain_pct": 100.0 * (gf_acc - df_acc) / max(1e-12, df_acc),
                    "DF_macro_f1": float(df_row["macro_f1_mean"].iloc[0]),
                    "GF_full_macro_f1": float(gf_row["macro_f1_mean"].iloc[0]),
                })
        pd.DataFrame(rows).to_csv(out_root / "main_table_df_vs_gf.csv", index=False)

    if geom_files:
        geom = pd.concat([pd.read_csv(p) for p in geom_files], ignore_index=True)
        geom.to_csv(out_root / "geometry_all_runs.csv", index=False)
        geom_summary = (
            geom
            .groupby(["dataset", "label_frac", "method"], as_index=False)
            .agg(
                intrinsic_dim_pr_mean=("intrinsic_dim_pr", "mean"),
                intrinsic_dim_pr_std=("intrinsic_dim_pr", "std"),
                silhouette_mean=("silhouette", "mean"),
                silhouette_std=("silhouette", "std"),
                linear_sep_acc_mean=("linear_sep_acc", "mean"),
                linear_sep_acc_std=("linear_sep_acc", "std"),
                trustworthiness_mean=("trustworthiness", "mean"),
                trustworthiness_std=("trustworthiness", "std"),
            )
        )
        geom_summary.to_csv(out_root / "geometry_summary_all_datasets.csv", index=False)


def parse_args():
    p = argparse.ArgumentParser(description="Five-dataset validation for form--law geometry-first learning.")

    p.add_argument("--data-root", type=str, required=True)
    p.add_argument("--out-root", type=str, required=True)
    p.add_argument("--datasets", nargs="+", default=["cifar10", "fashionmnist", "pcam", "breast_cancer", "covertype"])
    p.add_argument("--label-fracs", nargs="+", type=float, default=[0.01, 0.05, 0.10])
    p.add_argument("--seeds", nargs="+", type=int, default=[13, 29, 47])
    p.add_argument("--download", type=int, default=0)

    p.add_argument("--image-size", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--z-dim", type=int, default=64)

    p.add_argument("--pretrain-epochs", type=int, default=40)
    p.add_argument("--calib-epochs", type=int, default=80)
    p.add_argument("--df-epochs", type=int, default=80)

    p.add_argument("--lr-pretrain", type=float, default=1e-3)
    p.add_argument("--lr-calib", type=float, default=1e-3)
    p.add_argument("--lr-df", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)

    p.add_argument("--inv-weight", type=float, default=1.0)
    p.add_argument("--smooth-weight", type=float, default=0.25)
    p.add_argument("--dim-weight", type=float, default=0.02)
    p.add_argument("--var-weight", type=float, default=0.10)
    p.add_argument("--knn-smooth-k", type=int, default=5)

    p.add_argument("--max-train-samples", type=int, default=20000)
    p.add_argument("--max-unlabeled-samples", type=int, default=30000)
    p.add_argument("--max-test-samples", type=int, default=10000)
    p.add_argument("--max-diag-samples", type=int, default=2500)

    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--save-tsne", type=int, default=0)
    p.add_argument("--finetune-encoder", type=int, default=0)
    p.add_argument("--patience", type=int, default=20)

    args = p.parse_args()

    cfg = Config(
        data_root=args.data_root,
        out_root=args.out_root,
        datasets=args.datasets,
        label_fracs=args.label_fracs,
        seeds=args.seeds,
        download=args.download,
        image_size=args.image_size,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        z_dim=args.z_dim,
        pretrain_epochs=args.pretrain_epochs,
        calib_epochs=args.calib_epochs,
        df_epochs=args.df_epochs,
        lr_pretrain=args.lr_pretrain,
        lr_calib=args.lr_calib,
        lr_df=args.lr_df,
        weight_decay=args.weight_decay,
        inv_weight=args.inv_weight,
        smooth_weight=args.smooth_weight,
        dim_weight=args.dim_weight,
        var_weight=args.var_weight,
        knn_smooth_k=args.knn_smooth_k,
        max_train_samples=args.max_train_samples,
        max_unlabeled_samples=args.max_unlabeled_samples,
        max_test_samples=args.max_test_samples,
        max_diag_samples=args.max_diag_samples,
        num_workers=args.num_workers,
        device=args.device,
        save_tsne=args.save_tsne,
        finetune_encoder=args.finetune_encoder,
        patience=args.patience,
    )
    return cfg


def main():
    cfg = parse_args()
    out_root = Path(cfg.out_root)
    ensure_dir(out_root)
    save_json(asdict(cfg), out_root / "config.json")

    device = get_device(cfg.device)
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Output root: {out_root}")

    failures = []
    for dataset_name in cfg.datasets:
        try:
            run_one_dataset(dataset_name, cfg, device)
            build_global_summary(out_root)
        except Exception as e:
            print(f"[ERROR] Dataset {dataset_name} failed: {e}")
            failures.append({"dataset": dataset_name, "error": str(e)})
            pd.DataFrame(failures).to_csv(out_root / "failures.csv", index=False)

    build_global_summary(out_root)

    if failures:
        print("\n[WARN] Some datasets failed. See failures.csv")
        for f in failures:
            print(f"  - {f['dataset']}: {f['error']}")
    else:
        print("\n[DONE] All datasets completed successfully.")

    print(f"[DONE] Summary files saved in: {out_root}")


if __name__ == "__main__":
    main()
