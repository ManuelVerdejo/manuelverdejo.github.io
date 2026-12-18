# House Price Prediction (California Housing)

Comparative regression pipeline evaluating linear, ensemble, gradient boosting, and kernel methods on the California Housing dataset with leak-free `Pipeline` scaling, shuffled K-Fold cross-validation, feature importance, and residual diagnostics.

> **Dataset Note:** The California Housing target (`MedHouseVal`, in \$100k units) is right-censored at `5.00001` (\$500,001). An offline synthetic fallback (`--synthetic`) is included when network access is unavailable.

## Models Evaluated
- Linear Regression, Ridge, Lasso (encapsulated in `Pipeline([StandardScaler, model])`)
- Random Forest (with `GridSearchCV` tuned strictly on `X_train`) & Gradient Boosting Regressor
- XGBoost & LightGBM (optional, guarded imports)
- Support Vector Regression (SVR inside `StandardScaler` pipeline)

## Files
- [`house_price_prediction.py`](house_price_prediction.py) — Leak-free training, CV, evaluation (`MAE`, `MSE`, `RMSE`, `R²`), residual diagnostic plots, and `metrics.json` export.
- [`tests/test_house_price.py`](tests/test_house_price.py) — Fast automated `pytest` suite covering scaling parity, zero test leakage, metric invariants, and headless CLI smoke execution.
- [`Manual.pdf`](Manual.pdf) — Technical documentation and methodology guide.

## Quick Start
```bash
pip install -r requirements.txt
python house_price_prediction.py
python house_price_prediction.py --synthetic --fast --output-dir output
pytest tests/ -v
```
