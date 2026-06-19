#!/usr/bin/env python3
"""Validate result folders before claiming a run is complete."""

from __future__ import annotations

import argparse
from pathlib import Path

from form_law.reporting import load_csv_checked


def main():
    parser = argparse.ArgumentParser(description="Gate Form--Law Learning result folders.")
    parser.add_argument("--run-dir", required=True, help="Output root produced by a validation script.")
    parser.add_argument("--min-rows", type=int, default=1)
    parser.add_argument("--expect-global-summary", type=int, default=0)
    args = parser.parse_args()

    root = Path(args.run_dir)
    if not root.exists():
        raise FileNotFoundError(root)

    checked = []
    candidates = [
        root / "summary_all_datasets.csv",
        root / "metrics_tabular.csv",
        root / "metrics_tabular_smoke.csv",
        root / "metrics_robustness.csv",
        root / "metrics_geometry.csv",
        root / "metrics_per_run.csv",
    ]
    for p in candidates:
        if p.exists():
            df = load_csv_checked(p, min_rows=args.min_rows)
            checked.append((str(p), len(df), len(df.columns)))

    if args.expect_global_summary and not (root / "summary_all_datasets.csv").exists():
        raise FileNotFoundError(root / "summary_all_datasets.csv")
    if not checked:
        raise RuntimeError(f"No recognized result CSVs found in {root}")

    print("[OK] Result gate passed.")
    for path, rows, cols in checked:
        print(f"  - {path}: {rows} rows, {cols} columns")


if __name__ == "__main__":
    main()
