"""Automated pytest suite for Fleet Fuel Prediction & Anomaly Detection."""

import sys
from pathlib import Path

PROJ_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))

from fleet_anomaly_detection import run_fleet_pipeline  # noqa: E402


def test_fleet_ml_pipeline():
    metrics = run_fleet_pipeline()

    assert metrics["dataset_trips"] == 1500
    assert metrics["fuel_model_r2"] > 0.85
    assert metrics["anomaly_recall"] >= 0.70
    assert metrics["anomaly_precision"] >= 0.65
    assert metrics["estimated_annual_savings_eur"] > 0

    for rel in [
        "data/fleet_trips.csv",
        "output/metrics.json",
        "figures/fuel_anomalies.svg",
        "figures/route_profitability.svg",
        "calculator/index.html",
    ]:
        p = PROJ_DIR / rel
        assert p.exists() and p.stat().st_size > 200, f"Missing output: {rel}"
