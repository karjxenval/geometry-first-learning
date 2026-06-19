#!/usr/bin/env python3
"""Minimal API-level example for Form--Law Learning utilities."""

from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from form_law.geometry import participation_ratio_np, knn_graph_smoothness_np
from form_law.reproducibility import set_global_seed

set_global_seed(13)
X = StandardScaler().fit_transform(load_breast_cancer().data)
Z = PCA(n_components=8, random_state=13).fit_transform(X)
print("participation_ratio=", round(participation_ratio_np(Z), 4))
print("knn_smoothness=", round(knn_graph_smoothness_np(Z, k=8), 4))
