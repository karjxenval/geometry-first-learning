import numpy as np
import pytest

from form_law.data_splits import stratified_subset_indices


def test_stratified_subset_has_each_class():
    y = np.array([0] * 20 + [1] * 20 + [2] * 20)
    idx = stratified_subset_indices(y, frac=0.1, seed=13)
    assert set(y[idx]) == {0, 1, 2}


def test_stratified_subset_rejects_bad_fraction():
    y = np.array([0, 1, 1, 0])
    with pytest.raises(ValueError):
        stratified_subset_indices(y, frac=0.0, seed=1)
