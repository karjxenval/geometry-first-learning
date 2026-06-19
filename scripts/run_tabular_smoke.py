#!/usr/bin/env python3
"""Fast smoke validation for Form--Law Learning on Breast Cancer.

This script is intentionally lightweight. It is designed for CI, laptops, and
pre-release checks. It does not replace the full five-dataset validation.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from form_law.data_splits import stratified_subset_indices
from form_law.geometry import participation_ratio_np, knn_graph_smoothness_np
from form_law.reporting import ensure_dir, save_json, write_markdown_summary
from form_law.reproducibility import collect_environment_report, set_global_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs/tabular_smoke")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--label-frac", type=float, default=0.10)
    args = parser.parse_args()

    set_global_seed(args.seed)
    out = ensure_dir(args.out)
    t0 = perf_counter()

    from sklearn.datasets import load_breast_cancer
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    data = load_breast_cancer()
    X = StandardScaler().fit_transform(data.data)
    y = data.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=args.seed, stratify=y
    )
    labeled = stratified_subset_indices(y_train, frac=args.label_frac, seed=args.seed)

    # Data-first baseline: logistic regression on low-label data.
    df_model = LogisticRegression(max_iter=2000, solver="liblinear")
    df_model.fit(X_train[labeled], y_train[labeled])
    p_df = df_model.predict_proba(X_test)[:, 1]
    pred_df = (p_df >= 0.5).astype(int)

    # Geometry-first baseline: unsupervised PCA on all training data, then low-label calibration.
    z_dim = min(8, X_train.shape[1])
    pca = PCA(n_components=z_dim, random_state=args.seed)
    Z_train = pca.fit_transform(X_train)
    Z_test = pca.transform(X_test)
    gf_model = LogisticRegression(max_iter=2000, solver="liblinear")
    gf_model.fit(Z_train[labeled], y_train[labeled])
    p_gf = gf_model.predict_proba(Z_test)[:, 1]
    pred_gf = (p_gf >= 0.5).astype(int)

    rows = []
    for method, pred, prob, z in [
        ("data_first_logreg", pred_df, p_df, X_test),
        ("geometry_first_pca_logreg", pred_gf, p_gf, Z_test),
    ]:
        rows.append({
            "method": method,
            "dataset": "breast_cancer",
            "seed": args.seed,
            "label_frac": args.label_frac,
            "n_labeled": int(len(labeled)),
            "test_acc": float(accuracy_score(y_test, pred)),
            "test_f1": float(f1_score(y_test, pred)),
            "test_auc": float(roc_auc_score(y_test, prob)),
            "latent_participation_ratio": float(participation_ratio_np(z)),
            "latent_knn_smoothness": float(knn_graph_smoothness_np(z, k=8)),
        })
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "metrics_tabular_smoke.csv", index=False)
    save_json({
        "environment": collect_environment_report().to_dict(),
        "seed": args.seed,
        "label_frac": args.label_frac,
        "wall_seconds": perf_counter() - t0,
    }, out / "run_config.json")
    write_markdown_summary(
        out / "summary.md",
        "Form--Law tabular smoke summary",
        {
            "Purpose": "Fast low-label sanity check comparing a data-first baseline against an unsupervised geometry-first PCA calibration baseline.",
            "Result files": "`metrics_tabular_smoke.csv`, `run_config.json`.",
            "Interpretation": "This smoke test only checks that the repository is runnable. Use `scripts/run_complete_validation.py` for manuscript-level evidence.",
        },
    )
    print(metrics.to_string(index=False))
    print(f"[OK] Smoke results written to {out}")


if __name__ == "__main__":
    main()
