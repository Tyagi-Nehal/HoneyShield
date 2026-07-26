import sys
sys.path.insert(0, ".")

import pandas as pd
from src.models.train import time_split


def _make_df(n_normal=100, n_rare=1):
    rows = []
    for i in range(n_normal):
        rows.append({"timestamp": pd.Timestamp("2026-01-01") + pd.Timedelta(hours=i),
                     "label": "normal", "anomaly_type": None})
    for i in range(n_rare):
        rows.append({"timestamp": pd.Timestamp("2026-01-01") + pd.Timedelta(hours=n_normal + i),
                     "label": "anomaly", "anomaly_type": "device_spoofing"})
    return pd.DataFrame(rows)


def test_stratified_split_guarantees_min_test_coverage():
    """A rare class that would naturally land entirely on the train side of
    a pure time split must still get moved into test."""
    df = _make_df(n_normal=100, n_rare=3)
    train, test, cutoff = time_split(df, train_frac=0.99, min_test_per_class=3)
    n_in_test = (test["anomaly_type"] == "device_spoofing").sum()
    assert n_in_test >= 3


def test_split_preserves_total_row_count():
    df = _make_df(n_normal=100, n_rare=5)
    train, test, _ = time_split(df, train_frac=0.7)
    assert len(train) + len(test) == len(df)


def test_split_with_sufficient_natural_coverage_is_unchanged():
    df = _make_df(n_normal=100, n_rare=5)
    train, test, _ = time_split(df, train_frac=0.5, min_test_per_class=1)
    n_in_test = (test["anomaly_type"] == "device_spoofing").sum()
    assert n_in_test >= 1
