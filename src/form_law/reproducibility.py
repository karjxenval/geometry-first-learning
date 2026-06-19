"""Reproducibility utilities for Form--Law Learning experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import platform
import random
from typing import Any, Dict, Optional

import numpy as np


@dataclass(frozen=True)
class EnvironmentReport:
    """Small environment snapshot for reproducible experiment logs."""

    python: str
    platform: str
    numpy: str
    torch: Optional[str] = None
    torchvision: Optional[str] = None
    cuda_available: Optional[bool] = None
    cuda_device_count: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def set_global_seed(seed: int, deterministic_torch: bool = True) -> None:
    """Set Python, NumPy, and, if installed, PyTorch random seeds.

    Parameters
    ----------
    seed:
        Integer seed used across supported libraries.
    deterministic_torch:
        If True and torch is installed, request deterministic CUDA/cuDNN behavior.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception:
        # Torch is optional for lightweight repository checks.
        pass


def collect_environment_report() -> EnvironmentReport:
    """Collect package/platform versions without making torch mandatory."""
    torch_version = None
    torchvision_version = None
    cuda_available = None
    cuda_device_count = None
    try:
        import torch

        torch_version = torch.__version__
        cuda_available = bool(torch.cuda.is_available())
        cuda_device_count = int(torch.cuda.device_count())
    except Exception:
        pass
    try:
        import torchvision

        torchvision_version = torchvision.__version__
    except Exception:
        pass
    return EnvironmentReport(
        python=platform.python_version(),
        platform=platform.platform(),
        numpy=np.__version__,
        torch=torch_version,
        torchvision=torchvision_version,
        cuda_available=cuda_available,
        cuda_device_count=cuda_device_count,
    )
