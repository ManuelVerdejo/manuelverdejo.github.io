"""Automated pytest suite for Fleet Fuel Prediction & Anomaly Detection."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

PROJ_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))

from fleet_anomaly_detection import (  # noqa: E402
    _render_corridor_margin_svg,
    _render_fuel_anomalies_svg,
    generate_fleet_dataset,
    run_fleet_pipeline,
)


def test_fleet_dataset_deterministic(tmp_path):
    df1 = generate_fleet_dataset(n_trips=120, seed=42, data_dir=tmp_path / "a")
    df2 = generate_fleet_dataset(n_trips=120, seed=42, data_dir=tmp_path / "b")
    assert df1.equals(df2)
    assert {"trip_id", "diesel_eur_l", "expected_fuel_l", "actual_fuel_l", "is_true_anomaly"}.issubset(df1.columns)
    assert (df1["distance_km"] > 0).all()


def test_fleet_ml_pipeline_isolated(tmp_path):
    metrics = run_fleet_pipeline(base_dir=tmp_path, n_trips=1500, seed=42)

    assert metrics["dataset_trips"] == 1500
    assert metrics["train_trips"] + metrics["test_trips"] == 1500
    assert metrics["fuel_model_r2"] > 0.85
    assert 0.0 <= metrics["anomaly_precision"] <= 1.0
    assert 0.0 <= metrics["anomaly_recall"] <= 1.0
    assert 0.0 <= metrics["anomaly_f1"] <= 1.0
    assert metrics["anomaly_recall"] >= 0.70
    assert metrics["anomaly_precision"] >= 0.65
    assert metrics["sample_excess_fuel_cost_eur"] > 0
    assert metrics["estimated_annual_savings_eur"] > 0

    for rel in [
        "data/fleet_trips.csv",
        "output/metrics.json",
        "figures/fuel_anomalies.svg",
        "figures/route_profitability.svg",
    ]:
        p = tmp_path / rel
        assert p.exists() and p.stat().st_size > 200, f"Missing output: {rel}"

    # Validate SVG XML structure
    ET.fromstring((tmp_path / "figures/fuel_anomalies.svg").read_text(encoding="utf-8"))
    ET.fromstring((tmp_path / "figures/route_profitability.svg").read_text(encoding="utf-8"))


def test_svg_negative_margin_and_constant_distance(tmp_path):
    corridor_svg = tmp_path / "neg.svg"
    _render_corridor_margin_svg(
        [{"route_corridor": "Loss Route", "net_margin_pct": -12.5, "cost_per_km": 1.85}],
        corridor_svg,
    )
    root = ET.fromstring(corridor_svg.read_text(encoding="utf-8"))
    for rect in root.iter("{http://www.w3.org/2000/svg}rect"):
        w = rect.attrib.get("width", "")
        if not w.endswith("%"):
            assert float(w) >= 0.0

    import pandas as pd
    df = pd.DataFrame([
        {"trip_id": "T1", "distance_km": 500.0, "actual_fuel_l": 160.0, "pred_fuel_l": 155.0, "predicted_anomaly": 0},
        {"trip_id": "T2", "distance_km": 500.0, "actual_fuel_l": 210.0, "pred_fuel_l": 155.0, "predicted_anomaly": 1},
    ])
    anom_svg = tmp_path / "anom.svg"
    _render_fuel_anomalies_svg(df, anom_svg)
    ET.fromstring(anom_svg.read_text(encoding="utf-8"))
