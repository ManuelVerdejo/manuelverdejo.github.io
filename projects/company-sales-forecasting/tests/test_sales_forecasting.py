"""Automated pytest suite for Company Sales Forecasting utilities."""

import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJ_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))

from sales_forecasting import (  # noqa: E402
    apply_iqr_bounds,
    bootstrap_prediction_intervals,
    create_advanced_dummy_data,
    create_lag_rolling_features,
    create_time_features,
    fit_iqr_bounds,
    metrics_table,
)


def test_dummy_data_schema_and_determinism():
    df1 = create_advanced_dummy_data("2024-01-01", "2024-03-31", seed=42)
    df2 = create_advanced_dummy_data("2024-01-01", "2024-03-31", seed=42)
    assert df1.equals(df2)
    assert list(df1.columns) == ["date", "sales", "marketing_spend"]
    assert (df1["sales"] >= 0).all()
    assert (df1["marketing_spend"] >= 0).all()


def test_time_features_cyclical_bounds():
    df = create_advanced_dummy_data("2024-01-01", "2024-01-20", seed=7)
    feat = create_time_features(df)
    for col in ("sin_day", "cos_day", "sin_month", "cos_month"):
        assert (feat[col] >= -1.000001).all() and (feat[col] <= 1.000001).all()
    assert set(feat["is_weekend"].unique()).issubset({0, 1})


def test_lag_rolling_no_lookahead():
    dates = pd.date_range("2024-01-01", periods=40, freq="D")
    df = pd.DataFrame({"date": dates, "sales": np.arange(1, 41, dtype=float)})
    lagged = create_lag_rolling_features(df, "sales")
    # First retained row is index 28 (date 2024-01-29, sales=29)
    first = lagged.iloc[0]
    assert first["sales_lag_7"] == first["sales"] - 7
    assert first["sales_lag_14"] == first["sales"] - 14
    assert first["sales_lag_28"] == first["sales"] - 28
    # Rolling mean of previous 7 days ends strictly at t-1
    expected_roll7 = np.mean(np.arange(first["sales"] - 7, first["sales"]))
    assert math.isclose(first["sales_roll_mean_7"], expected_roll7, rel_tol=1e-9)


def test_iqr_bounds_train_only():
    train = pd.DataFrame({"sales": [10.0, 12.0, 11.0, 13.0, 12.0, 100.0]})
    test = pd.DataFrame({"sales": [11.0, 500.0]})
    bounds = fit_iqr_bounds(train, "sales")
    clipped_test = apply_iqr_bounds(test, "sales", bounds)
    assert clipped_test["sales"].max() <= bounds[1]
    assert test["sales"].iloc[1] == 500.0  # original unclipped test preserved


def test_metrics_table_and_bootstrap_intervals():
    idx = pd.date_range("2024-07-01", periods=4, freq="D")
    y_true = pd.Series([0.0, 10.0, 20.0, 30.0], index=idx)
    y_pred = pd.Series([1.0, 12.0, 18.0, 33.0], index=idx)
    m = metrics_table(y_true, y_pred)
    assert math.isclose(m["MAE"], (1 + 2 + 2 + 3) / 4)
    assert math.isclose(m["RMSE"], math.sqrt((1 + 4 + 4 + 9) / 4))
    assert math.isfinite(m["MAPE(%)"]) and math.isfinite(m["sMAPE(%)"])

    lower, upper = bootstrap_prediction_intervals(np.array([-2.0, 0.0, 2.0]), np.array([10.0, 20.0]), n_boot=200, seed=42)
    assert (lower <= upper).all()
