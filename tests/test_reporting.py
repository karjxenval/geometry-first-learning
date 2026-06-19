import pandas as pd
import pytest

from form_law.reporting import load_csv_checked


def test_load_csv_checked(tmp_path):
    p = tmp_path / "x.csv"
    pd.DataFrame({"a": [1], "b": [2]}).to_csv(p, index=False)
    df = load_csv_checked(p, required_columns=["a"], min_rows=1)
    assert len(df) == 1


def test_load_csv_checked_missing_column(tmp_path):
    p = tmp_path / "x.csv"
    pd.DataFrame({"a": [1]}).to_csv(p, index=False)
    with pytest.raises(ValueError):
        load_csv_checked(p, required_columns=["missing"])
