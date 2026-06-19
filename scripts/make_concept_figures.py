#!/usr/bin/env python3
"""Generate clean conceptual figures without hard-coded local paths."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save(fig, out_dir: Path, name: str):
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Make Form--Law Learning concept figures.")
    parser.add_argument("--out", default="runs/concept_figures")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    theta = np.linspace(0, 2 * np.pi, 300)
    x = np.cos(theta)
    y = 0.5 * np.sin(theta)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, y)
    ax.scatter([0], [0])
    ax.text(0, 0, "φ(x)", fontsize=12)
    ax.set_title("Smooth low-dimensional form inside ambient space")
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, out, "form_manifold")

    fig, ax = plt.subplots(figsize=(4, 4))
    circle = plt.Circle((0, 0), 1, fill=False)
    ax.add_artist(circle)
    ax.scatter([0.3, -0.2], [0.4, -0.1])
    ax.text(0.3, 0.5, "g1", fontsize=12)
    ax.text(-0.2, -0.2, "g2", fontsize=12)
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Candidate law space")
    save(fig, out, "law_space")

    fig, ax = plt.subplots(figsize=(7, 3))
    xs = [0.12, 0.36, 0.60, 0.84]
    labels = ["Form", "Law", "Data", "Calibration"]
    for a, b in zip(xs[:-1], xs[1:]):
        ax.plot([a, b], [0.5, 0.5], "-")
    for x0, lab in zip(xs, labels):
        ax.text(x0, 0.5, lab, ha="center", va="center", bbox=dict(facecolor="white"))
    ax.axis("off")
    ax.set_title("Form--Law Learning pipeline")
    save(fig, out, "form_law_pipeline")
    print(f"[OK] Figures written to {out}")


if __name__ == "__main__":
    main()
