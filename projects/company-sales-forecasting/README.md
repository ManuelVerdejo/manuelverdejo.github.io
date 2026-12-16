# Company Sales Forecasting (Prophet + XGBoost Hybrid)

Advanced time-series forecasting pipeline combining **Prophet** (trend and multi-period seasonality) with **XGBoost** (exogenous features and lag engineering), enhanced with **SHAP** explainability and `statsmodels` diagnostics.

## Capabilities
- Extended calendar, lag, and rolling feature engineering.
- Hybrid Prophet + XGBoost residual modeling.
- Time-series diagnostics: seasonal decomposition, ACF/PACF, and residual analysis.
- Model interpretability with SHAP values and visual reporting.

## Files
- [`sales_forecasting.py`](sales_forecasting.py) — Full forecasting, diagnostic, and plotting pipeline.
- [`Manual.pdf`](Manual.pdf) — Technical manual.

## Quick Start
```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost prophet shap statsmodels
python sales_forecasting.py
```
