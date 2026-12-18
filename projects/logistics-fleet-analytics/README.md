# Logistics Fleet Analytics — Fuel Anomaly ML & Route Cost-Benefit Calculator

Anonymized case study inspired by real European road-freight analytics: combining **Gradient Boosting fuel consumption baseline modeling**, **Isolation Forest anomaly alerting**, **corridor cost/km & margin benchmarking**, and a **live browser Route Cost-Benefit Comparator**.

## Case Study Summary
- **Business Problem:** Detect excessive fuel consumption (mechanical drag, inefficient routing, or fuel leakage) across multi-corridor freight trips and evaluate toll vs. non-toll route profitability in real time.
- **Technical Solution:**
  1. [`fleet_anomaly_detection.py`](fleet_anomaly_detection.py) — Generates a reproducible synthetic dataset (`data/fleet_trips.csv`), performs a stratified 70/30 train/test split without label leakage, trains a robust Huber-loss `GradientBoostingRegressor` baseline (held-out `R² = 0.990`, `MAE = 7.1 L`), fits `IsolationForest` on training residuals, evaluates strictly on the held-out split (`96.2%` precision, `100%` recall, `F1 = 0.980`, `€11,156` sample excess fuel savings), and outputs [`output/metrics.json`](output/metrics.json) and SVG charts.
  2. [`calculator/index.html`](calculator/index.html) — Client-side interactive Route A vs. Route B comparator calculating total cost, EUR/km, net margin % (including loss-minimizing alerts), CO₂ footprint, and fuel anomaly alerts.
  3. [`tests/test_fleet_model.py`](tests/test_fleet_model.py) — Isolated `pytest` suite asserting dataset determinism, held-out R² and anomaly precision/recall, positive EUR savings, and SVG XML validity.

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
