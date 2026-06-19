"""Form--Law Learning: reusable utilities for geometry-first learning experiments.

This package contains lightweight, tested components used by the public
research scripts in this repository. The large benchmark scripts remain in
`scripts/` because they are experiment drivers; core reusable utilities live
here.
"""

from .reproducibility import set_global_seed, EnvironmentReport
from .geometry import (
    pairwise_squared_distances_np,
    participation_ratio_np,
    knn_graph_smoothness_np,
)
from .data_splits import stratified_subset_indices, stratified_train_val_split
from .reporting import ensure_dir, save_json, load_csv_checked, write_markdown_summary

__all__ = [
    "set_global_seed",
    "EnvironmentReport",
    "pairwise_squared_distances_np",
    "participation_ratio_np",
    "knn_graph_smoothness_np",
    "stratified_subset_indices",
    "stratified_train_val_split",
    "ensure_dir",
    "save_json",
    "load_csv_checked",
    "write_markdown_summary",
]

__version__ = "0.1.0"
