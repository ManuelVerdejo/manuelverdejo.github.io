# Explainable AI (XAI) & Fairness Audit Pipeline (Healthcare / TabNet)

Comprehensive Trustworthy AI (TAI) auditing system built around **TabNet** on a **reproducible synthetic clinical cohort modeled after the MIMIC-IV ICU schema** (ensuring full reproducibility with zero protected health data exposure). Combines **SHAP** and **LIME** local/global explanations, **DiCE** counterfactuals, **Fairness** bias auditing (Demographic Parity gap `0.16`, Equal Opportunity gap `0.14`, intersectionality), an interactive dashboard, and automated PDF reporting.

## Visual Highlights

| SHAP Summary | Fairness Metrics |
| :---: | :---: |
| ![SHAP Summary](output/figures/05_shap_summary.png) | ![Fairness Metrics](output/figures/06_fairness_metrics.png) |

| ROC Curve | Model Comparison |
| :---: | :---: |
| ![ROC Curve](output/figures/01_roc_curve.png) | ![Model Comparison](output/figures/08_model_comparison.png) |

## Structure & Key Outputs
- `main.py` / `run_main.py` / `quick_start.py` — Pipeline entrypoints.
- `src/` — Data processing, TabNet model wrapper, SHAP/LIME/DiCE explainers, fairness auditor, and report/dashboard generators.
- `config/config.yaml` — Experiment and auditing parameters.
- `dashboard.jsx` — React/Recharts interactive audit UI component.
- [`output/dashboard/xai_dashboard.html`](output/dashboard/xai_dashboard.html) — Summary HTML dashboard.
- [`output/reports/Informe_Ejecutivo_XAI.pdf`](output/reports/Informe_Ejecutivo_XAI.pdf) — Executive audit report (AUC `0.89`, SHAP fidelity `0.92`).
- [`output/reports/documentation.md`](output/reports/documentation.md) & [`output/reports/executive_summary.txt`](output/reports/executive_summary.txt).

## Quick Start
```bash
pip install -r requirements.txt
python run_main.py
```
