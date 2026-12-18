# Company Sales Forecasting (Prophet + XGBoost Hybrid)

Time-series forecasting pipeline combining **Prophet** (trend and multi-period seasonality) with **XGBoost** (exogenous features and recursive lag/rolling engineering), enhanced with **SHAP** explainability and `statsmodels` ACF/PACF & seasonal diagnostics.

> **Data Note:** Generates a deterministic synthetic daily retail sales dataset (2022–2024) with trend, weekly/annual seasonality, holiday spikes, and marketing spend. IQR outlier bounds are fitted strictly on the training split, and XGBoost evaluates multi-step forecasts recursively without target leakage.

## Capabilities
- Extended calendar (cyclical sin/cos), lag, and rolling feature engineering.
- Train-only IQR clipping and recursive multi-step XGBoost / Hybrid Prophet + XGBoost forecasting.
- Time-series diagnostics: seasonal decomposition, ACF/PACF, and residual analysis.
- Model interpretability with SHAP values and visual reporting.

## Files
- [`sales_forecasting.py`](sales_forecasting.py) — Full forecasting, diagnostic, and CLI pipeline.
- [`tests/test_sales_forecasting.py`](tests/test_sales_forecasting.py) — Fast unit tests for feature engineering, no-lookahead lags, train-only IQR bounds, and metrics.
- [`Manual.pdf`](Manual.pdf) — Technical manual.

## Quick Start
```bash
pip install -r requirements.txt
python sales_forecasting.py --verbose --no-show
pytest tests/ -v
```
