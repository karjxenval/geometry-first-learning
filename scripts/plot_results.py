#!/usr/bin/env python3
"""Plot label-scaling and ablation summaries from a Form--Law result CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def find_column(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="CSV containing method/fraction/accuracy columns.")
    parser.add_argument("--out", default="runs/plots")
    args = parser.parse_args()
    csv = Path(args.csv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv)

    xcol = find_column(df, ["n_labeled", "label_frac", "label_fraction", "fraction"])
    if xcol is None:
        raise ValueError("Could not find a label-count or label-fraction column.")

    method_col = find_column(df, ["method", "candidate"])
    acc_col = find_column(df, ["test_acc", "accuracy", "mean_test_acc", "acc", "val_acc"])

    if method_col and acc_col:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for method, g in df.groupby(method_col):
            g = g.sort_values(xcol)
            ax.plot(g[xcol], g[acc_col], marker="o", label=str(method))
        ax.set_xlabel(xcol)
        ax.set_ylabel(acc_col)
        ax.set_title("Label-scaling performance")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "label_scaling_curve.png", dpi=300)
        fig.savefig(out / "label_scaling_curve.pdf")
        plt.close(fig)
    else:
        # Support older wide format.
        cols = [c for c in df.columns if c.endswith("test_acc") or c.endswith("_acc")]
        if not cols:
            raise ValueError("No accuracy columns found.")
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for c in cols:
            ax.plot(df[xcol], df[c], marker="o", label=c)
        ax.set_xlabel(xcol); ax.set_ylabel("accuracy")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "label_scaling_curve.png", dpi=300)
        fig.savefig(out / "label_scaling_curve.pdf")
        plt.close(fig)

    print(f"[OK] Plots written to {out}")


if __name__ == "__main__":
    main()
