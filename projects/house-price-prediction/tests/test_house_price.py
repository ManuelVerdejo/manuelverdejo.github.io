"""Automated pytest suite for House Price Prediction."""

import json
import math
import sys
from pathlib import Path
from sklearn.model_selection import train_test_split

PROJ_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))

from house_price_prediction import (  # noqa: E402
    MATPLOTLIB_AVAILABLE,
    SEABORN_AVAILABLE,
    build_models,
    evaluate_models,
    extract_linear_coefficients,
    get_prediction_in_dollars,
    load_housing_data,
    run_pipeline,
)


def test_load_synthetic_data_and_dollar_conversion():
    X, y, source = load_housing_data(synthetic=True, seed=42, n_samples=150)
    assert source == "synthetic_housing"
    assert len(X) == 150 and len(y) == 150
    assert (y >= 0.15).all() and (y <= 5.00001).all()

    models = build_models(seed=42, fast=True)
    lr = models["LinearRegression"]
    lr.fit(X, y)
    usd = get_prediction_in_dollars(lr, X.iloc[[0]])
    assert math.isfinite(usd) and usd > 0


def test_pipeline_scaling_parity_and_metrics():
    X, y, _ = load_housing_data(synthetic=True, seed=7, n_samples=180)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=7)
    models = build_models(seed=7, fast=True)
    for m in models.values():
        m.fit(X_train, y_train)

    coeffs = extract_linear_coefficients(models, list(X.columns))
    assert list(coeffs.columns) == ["LinearRegression", "Ridge", "Lasso"]
    assert not coeffs.isna().any().any()

    df_res = evaluate_models(models, X_test, y_test)
    assert (df_res["MAE"] >= 0).all()
    for _, row in df_res.iterrows():
        assert math.isclose(row["RMSE"], math.sqrt(row["MSE"]), rel_tol=1e-9)
        assert math.isfinite(row["R2"])


def test_headless_cli_smoke(tmp_path):
    summary = run_pipeline(synthetic=True, fast=True, interactive=False, output_dir=tmp_path, seed=42)
    assert summary["source"] == "synthetic_housing"
    assert (tmp_path / "metrics.json").exists()
    if MATPLOTLIB_AVAILABLE:
        assert (tmp_path / "residual_diagnostics.png").exists()
    if MATPLOTLIB_AVAILABLE and SEABORN_AVAILABLE:
        assert (tmp_path / "correlation_heatmap.png").exists()
    loaded = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    model_names = {m["Model"] for m in loaded["metrics"]}
    assert "RandomForest_Tuned" in model_names
