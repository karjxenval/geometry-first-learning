#!/usr/bin/env python3
"""Environment checker for the Form--Law Learning repository."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

from form_law.reproducibility import collect_environment_report

REQUIRED = ["numpy", "pandas", "sklearn", "matplotlib"]
OPTIONAL_HEAVY = ["torch", "torchvision", "h5py", "PIL"]


def module_status(name: str):
    spec = importlib.util.find_spec(name)
    return spec is not None


def main():
    report = collect_environment_report().to_dict()
    report["required_modules"] = {m: module_status(m) for m in REQUIRED}
    report["optional_heavy_modules"] = {m: module_status(m) for m in OPTIONAL_HEAVY}
    print(json.dumps(report, indent=2))
    missing = [m for m in REQUIRED if not module_status(m)]
    if missing:
        print(f"[ERROR] Missing required modules: {missing}", file=sys.stderr)
        raise SystemExit(2)
    print("[OK] Environment is ready for lightweight repository checks.")
    if not module_status("torch") or not module_status("torchvision"):
        print("[WARN] Torch/TorchVision not found. Vision benchmark scripts will not run.")


if __name__ == "__main__":
    main()
