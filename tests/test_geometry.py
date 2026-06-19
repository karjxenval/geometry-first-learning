import numpy as np

from form_law.geometry import pairwise_squared_distances_np, participation_ratio_np, knn_graph_smoothness_np


def test_pairwise_distances_shape_and_diagonal():
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
    d2 = pairwise_squared_distances_np(x)
    assert d2.shape == (3, 3)
    assert np.allclose(np.diag(d2), 0.0)
    assert np.allclose(d2, d2.T)


def test_participation_ratio_bounds():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(50, 5))
    pr = participation_ratio_np(z)
    assert 1.0 <= pr <= 5.0


def test_knn_smoothness_nonnegative():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(20, 3))
    assert knn_graph_smoothness_np(z, k=4) >= 0.0
