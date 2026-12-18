# Credit Scoring System (Hybrid Architecture + XAI)

End-to-end banking credit risk scoring platform combining **Logistic Regression (Scorecard)**, **XGBoost**, **LightGBM**, and **Soft-Voting Ensemble**, paired with **Platt probability calibration**, **SHAP & LIME** explainability, **Basel III Monte Carlo risk modeling**, **guardrails**, and **PSI/Fairness monitoring**.

> **Methodological & Data Note:** Uses a reproducible 10,000-applicant synthetic credit portfolio (`generate_synthetic_applicants`), strict 60/20/20 Train/Validation/Test splitting (no test-set early stopping or pre-split imputation leakage), and validation-fitted Platt calibration prior to scorecard conversion and Expected Loss estimation. [`credit_scoring_system.html`](credit_scoring_system.html) is a static interactive executive showcase dashboard, while `credit_scoring_system.py` exports fresh pipeline metrics to `output/credit_scoring_metrics.json`.

## Highlights
- **Triple Architecture + Ensemble**: Logistic Regression alongside XGBoost, LightGBM, and Soft Voting, with WOE/IV diagnostics computed strictly on training folds.
- **Calibrated Scorecard & Guardrails**: `[300, 850]` PDO scorecard calibrated on validation data with multi-level business/risk guardrails (`CRITICO`, `ALTO`, `MEDIO`).
- **Risk Governance**: Shared-edge Population Stability Index (`PSI`), Monte Carlo portfolio simulation (forfeited interest on default, VaR 95% loss, Economic Capital), and fairness auditing.
- **Executive Dashboard**: Standalone interactive Plotly + Bootstrap report.

## Files
- [`credit_scoring_system.py`](credit_scoring_system.py) — Leak-free scoring, calibration, PSI, Monte Carlo, and JSON export pipeline with CLI.
- [`credit_scoring_system.html`](credit_scoring_system.html) — Interactive executive showcase dashboard.
- [`tests/test_credit_scoring.py`](tests/test_credit_scoring.py) — Automated `pytest` suite covering PSI shared bins, scorecard monotonicity, WOE/IV, guardrails, single-applicant evaluation, and fast smoke runs.
- [`Bases_Matematicas.pdf`](Bases_Matematicas.pdf) — Mathematical foundations and scorecard specification.
- [`output.txt`](output.txt) — Archived sample execution log from initial run.

## Quick Start
```bash
pip install -r requirements.txt
python credit_scoring_system.py --fast --output-dir output
pytest tests/ -v
```
