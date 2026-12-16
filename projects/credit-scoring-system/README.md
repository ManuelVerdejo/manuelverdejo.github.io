# Credit Scoring System (Hybrid Architecture + XAI)

End-to-end banking credit risk scoring platform combining **Logistic Regression (Scorecard with WOE/IV)**, **XGBoost**, **LightGBM**, and **Voting Ensemble**, paired with **SHAP & LIME** explainability, probability calibration, Monte Carlo simulation, and fairness/PSI monitoring.

## Highlights
- **Triple Architecture + Ensemble**: Interpretable WOE/IV scorecard alongside gradient-boosted trees.
- **Explainable AI (XAI)**: Global and local risk factor attribution via SHAP and LIME.
- **Risk Governance**: Population Stability Index (PSI), calibration curves, Brier score, and profitability simulation.
- **Executive Dashboard**: Standalone interactive Plotly + Bootstrap report.

## Files
- [`credit_scoring_system.py`](credit_scoring_system.py) — Core scoring, calibration, XAI, and simulation engine.
- [`credit_scoring_system.html`](credit_scoring_system.html) — Interactive executive dashboard.
- [`Bases_Matematicas.pdf`](Bases_Matematicas.pdf) — Mathematical foundations and scorecard specification.
- [`output.txt`](output.txt) — Sample execution output and metrics summary.

## Quick Start
```bash
pip install numpy pandas scikit-learn xgboost lightgbm shap lime
python credit_scoring_system.py
```
