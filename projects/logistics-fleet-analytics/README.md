# Logistics Fleet Analytics — Fuel Anomaly ML & Route Cost-Benefit Calculator

Anonymized case study inspired by real European road-freight analytics: combining **Gradient Boosting fuel consumption baseline modeling**, **Isolation Forest anomaly alerting**, **corridor cost/km & margin benchmarking**, and a **live browser Route Cost-Benefit Comparator**.

## Case Study Summary
- **Business Problem:** Detect excessive fuel consumption (mechanical drag, inefficient routing, or fuel leakage) across multi-corridor freight trips and evaluate toll vs. non-toll route profitability in real time.
- **Technical Solution:**
  1. [`fleet_anomaly_detection.py`](fleet_anomaly_detection.py) — Trains a `GradientBoostingRegressor` on normal trips (distance, payload, elevation gain, speed) and applies `IsolationForest` on consumption residuals to flag excessive fuel burn.
  2. [`calculator/index.html`](calculator/index.html) — Client-side interactive Route A vs. Route B comparator calculating total cost, EUR/km, net margin %, CO₂ footprint, and fuel anomaly alerts.
  3. [`tests/test_fleet_model.py`](tests/test_fleet_model.py) — Automated `pytest` suite asserting R², anomaly precision/recall, and positive EUR savings.

## Visual Results

| Fuel Anomaly Detection (GBR + Isolation Forest) | Corridor Net Margin & Cost/km |
| :---: | :---: |
| ![Fuel Anomalies](figures/fuel_anomalies.svg) | ![Route Profitability](figures/route_profitability.svg) |

## Quick Start
```bash
pip install -r requirements.txt
python fleet_anomaly_detection.py
pytest tests/ -v
```
