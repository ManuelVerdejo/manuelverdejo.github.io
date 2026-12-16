# House Price Prediction (California Housing)

Comparative regression pipeline evaluating linear, ensemble, gradient boosting, and kernel methods on the California Housing dataset with feature importance and residual diagnostics.

## Models Evaluated
- Linear Regression, Ridge, Lasso
- Random Forest & Gradient Boosting Regressor
- XGBoost & LightGBM
- Support Vector Regression (SVR)

## Files
- [`house_price_prediction.py`](house_price_prediction.py) — End-to-end training, scaling, evaluation (MAE, RMSE, R²), and comparison pipeline.
- [`Manual.pdf`](Manual.pdf) — Technical documentation and methodology guide.

## Quick Start
```bash
pip install pandas numpy scikit-learn xgboost lightgbm
python house_price_prediction.py
```
