"""
Comparador de Modelos de Regresión — California Housing Dataset
===============================================================
Evalúa Linear Regression, Ridge, Lasso, Random Forest, Gradient Boosting,
SVR, XGBoost y LightGBM con validación cruzada sin fuga de datos,
ajuste de hiperparámetros en train, diagnóstico de residuales y CLI.

Autor: Manuel Verdejo García
"""

import argparse
import json
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    matplotlib = None
    plt = None
    MATPLOTLIB_AVAILABLE = False

import numpy as np
import pandas as pd

try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    sns = None
    SEABORN_AVAILABLE = False
from sklearn.datasets import fetch_california_housing, make_regression
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    xgb = None
    XGBOOST_AVAILABLE = False

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    lgb = None
    LIGHTGBM_AVAILABLE = False

FEATURE_NAMES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]


def get_prediction_in_dollars(model, input_data: pd.DataFrame) -> float:
    """Return predicted home value in USD (dataset target is in $100k units)."""
    predicted_value = float(model.predict(input_data)[0])
    return predicted_value * 100000.0


def load_housing_data(synthetic: bool = False, seed: int = 42, n_samples: int = 1200):
    """Load California Housing or fall back to a realistic synthetic dataset offline."""
    if not synthetic:
        try:
            housing = fetch_california_housing()
            X = pd.DataFrame(data=housing.data, columns=housing.feature_names)
            y = pd.Series(housing.target, name="MedHouseVal")
            return X, y, "california_housing"
        except Exception as exc:
            print(f"[WARN] No se pudo descargar California Housing ({exc}). Usando datos sintéticos offline.")

    raw_X, raw_y = make_regression(
        n_samples=n_samples,
        n_features=len(FEATURE_NAMES),
        n_informative=6,
        noise=0.45,
        random_state=seed,
    )
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "MedInc": np.clip(3.8 + raw_X[:, 0] * 1.4, 0.5, 15.0),
        "HouseAge": np.clip(28.0 + raw_X[:, 1] * 10.0, 1.0, 52.0),
        "AveRooms": np.clip(5.4 + raw_X[:, 2] * 1.1, 2.0, 12.0),
        "AveBedrms": np.clip(1.1 + raw_X[:, 3] * 0.2, 0.7, 3.0),
        "Population": np.clip(1400.0 + raw_X[:, 4] * 500.0, 50.0, 6000.0),
        "AveOccup": np.clip(3.0 + raw_X[:, 5] * 0.6, 1.2, 6.0),
        "Latitude": np.clip(35.6 + raw_X[:, 6] * 1.5, 32.5, 42.0),
        "Longitude": np.clip(-119.5 + raw_X[:, 7] * 1.5, -124.3, -114.3),
    })
    y_scaled = 2.1 + 0.35 * (raw_y - raw_y.mean()) / max(raw_y.std(), 1e-6) + rng.normal(0, 0.1, n_samples)
    y = pd.Series(np.clip(y_scaled, 0.15, 5.00001), name="MedHouseVal")
    return X, y, "synthetic_housing"


def build_models(seed: int = 42, fast: bool = False) -> dict:
    """Build regression pipelines (scaled models encapsulated in sklearn Pipeline)."""
    n_est = 40 if fast else 100
    models = {
        "LinearRegression": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
        "Ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0, random_state=seed))]),
        "Lasso": Pipeline([("scaler", StandardScaler()), ("model", Lasso(alpha=0.01, random_state=seed))]),
        "RandomForest": RandomForestRegressor(n_estimators=n_est, random_state=seed, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=n_est, random_state=seed),
        "SVR": Pipeline([("scaler", StandardScaler()), ("model", SVR(kernel="rbf"))]),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = xgb.XGBRegressor(
            objective="reg:squarederror", n_estimators=n_est, random_state=seed, n_jobs=-1
        )
    if LIGHTGBM_AVAILABLE:
        models["LightGBM"] = lgb.LGBMRegressor(
            n_estimators=n_est, random_state=seed, verbose=-1, n_jobs=-1
        )
    return models


def evaluate_models(fitted_models: dict, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    """Evaluate all fitted models strictly on the held-out test set."""
    rows = []
    for name, model in fitted_models.items():
        y_pred = model.predict(X_test)
        mae = float(mean_absolute_error(y_test, y_pred))
        mse = float(mean_squared_error(y_test, y_pred))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_test, y_pred))
        rows.append({"Model": name, "MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2})
    return pd.DataFrame(rows).sort_values("RMSE", ascending=True).reset_index(drop=True)


def extract_linear_coefficients(fitted_models: dict, feature_names: list[str]) -> pd.DataFrame:
    """Extract standardized coefficients from scaled linear/regularized pipelines."""
    cols = {}
    for name in ("LinearRegression", "Ridge", "Lasso"):
        if name in fitted_models:
            est = fitted_models[name].named_steps["model"]
            cols[name] = est.coef_
    return pd.DataFrame(cols, index=feature_names)


def plot_diagnostics(
    data: pd.DataFrame,
    y_test: pd.Series,
    y_pred: np.ndarray,
    output_dir: Path,
    show: bool = False,
) -> list[Path]:
    """Generate and persist actual-vs-predicted, residual diagnostics, and correlation heatmap."""
    if not MATPLOTLIB_AVAILABLE:
        return []
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    residuals = np.asarray(y_test) - np.asarray(y_pred)

    # 1. Actual vs Predicted + Residual Diagnostics
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].scatter(y_test, y_pred, alpha=0.45, s=18)
    lims = [min(float(y_test.min()), float(y_pred.min())), max(float(y_test.max()), float(y_pred.max()))]
    axes[0].plot(lims, lims, "r--", lw=2)
    axes[0].set_xlabel("Actual ($100k USD)")
    axes[0].set_ylabel("Predicted ($100k USD)")
    axes[0].set_title("Actual vs. Predicted (Tuned RF)")
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(y_pred, residuals, alpha=0.45, s=18, color="#ea580c")
    axes[1].axhline(0.0, color="black", linestyle="--", lw=1.5)
    axes[1].set_xlabel("Predicted ($100k USD)")
    axes[1].set_ylabel("Residual (Actual - Pred)")
    axes[1].set_title("Residuals vs. Fitted")
    axes[1].grid(True, alpha=0.3)

    axes[2].hist(residuals, bins=30, color="#2563eb", alpha=0.8, edgecolor="white")
    axes[2].axvline(0.0, color="red", linestyle="--", lw=1.5)
    axes[2].set_xlabel("Residual")
    axes[2].set_ylabel("Frequency")
    axes[2].set_title("Residual Distribution")
    axes[2].grid(True, alpha=0.3)

    diag_path = output_dir / "residual_diagnostics.png"
    fig.tight_layout()
    fig.savefig(diag_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    saved.append(diag_path)

    # 2. Correlation heatmap
    if SEABORN_AVAILABLE:
        fig2, ax2 = plt.subplots(figsize=(10, 8))
        sns.heatmap(data.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax2)
        ax2.set_title("Feature & Target Correlation Matrix")
        corr_path = output_dir / "correlation_heatmap.png"
        fig2.tight_layout()
        fig2.savefig(corr_path, dpi=150)
        if show:
            plt.show()
        plt.close(fig2)
        saved.append(corr_path)
    return saved


def run_pipeline(
    synthetic: bool = False,
    fast: bool = False,
    interactive: bool = False,
    output_dir: Path | None = None,
    seed: int = 42,
    show: bool = False,
) -> dict:
    """Execute leak-free regression benchmark, GridSearchCV on train, and diagnostics."""
    out_dir = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parent / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y, source = load_housing_data(synthetic=synthetic, seed=seed)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)

    models = build_models(seed=seed, fast=fast)
    for model in models.values():
        model.fit(X_train, y_train)

    # Shuffled KFold strictly on training split (no test leakage or geographic ordering bias)
    cv = KFold(n_splits=3 if fast else 5, shuffle=True, random_state=seed)
    cv_scores = cross_val_score(models["RandomForest"], X_train, y_train, cv=cv, scoring="neg_mean_squared_error")
    cv_rmse = np.sqrt(-cv_scores)

    param_grid = (
        {"n_estimators": [30, 50], "max_depth": [8, 12]}
        if fast
        else {"n_estimators": [100, 200], "max_depth": [10, 20]}
    )
    grid_search = GridSearchCV(
        RandomForestRegressor(random_state=seed, n_jobs=-1),
        param_grid,
        cv=cv,
        scoring="neg_mean_squared_error",
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)
    best_rf = grid_search.best_estimator_
    models["RandomForest_Tuned"] = best_rf

    results_df = evaluate_models(models, X_test, y_test)
    coeff_df = extract_linear_coefficients(models, list(X.columns))

    rf_imp = pd.DataFrame({
        "feature": list(X.columns),
        "importance": best_rf.feature_importances_,
    }).sort_values("importance", ascending=False)

    print(f"Dataset source: {source} ({len(X)} rows)")
    print(f"Train CV RMSE (RandomForest): {cv_rmse.mean():.4f} +/- {cv_rmse.std():.4f}")
    print(f"GridSearchCV best params (train): {grid_search.best_params_}, CV RMSE: {np.sqrt(-grid_search.best_score_):.4f}")
    print("\nTest Set Evaluation:")
    print(results_df.to_string(index=False))
    print("\nStandardized Linear Coefficients (Pipeline StandardScaler):")
    print(coeff_df.round(4).to_string())
    print("\nFeature Importance (Tuned RandomForest):")
    print(rf_imp.to_string(index=False))

    if interactive:
        print("\nEnter California property features for prediction:")
        user_vals = []
        for feat in X.columns:
            while True:
                try:
                    user_vals.append(float(input(f"  {feat}: ")))
                    break
                except ValueError:
                    print("  Invalid number, please retry.")
        sample_df = pd.DataFrame([user_vals], columns=X.columns)
    else:
        sample_df = X_test.iloc[[0]]

    sample_preds = {name: round(get_prediction_in_dollars(m, sample_df), 2) for name, m in models.items()}

    full_df = X.copy()
    full_df["MedHouseVal"] = y
    best_preds = best_rf.predict(X_test)
    plot_diagnostics(full_df, y_test, best_preds, out_dir, show=show)

    summary = {
        "source": source,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "cv_rmse_mean": round(float(cv_rmse.mean()), 4),
        "grid_best_params": grid_search.best_params_,
        "metrics": results_df.to_dict(orient="records"),
        "sample_predictions_usd": sample_preds,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="California Housing regression benchmark.")
    parser.add_argument("--synthetic", action="store_true", help="Use offline synthetic housing data.")
    parser.add_argument("--fast", action="store_true", help="Run fast smoke configuration.")
    parser.add_argument("--interactive", action="store_true", help="Prompt interactively for sample prediction.")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "output")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-show", action="store_true", help="Skip plt.show() (always non-blocking with Agg).")
    args = parser.parse_args()

    run_pipeline(
        synthetic=args.synthetic,
        fast=args.fast,
        interactive=args.interactive,
        output_dir=args.output_dir,
        seed=args.seed,
        show=False,
    )


if __name__ == "__main__":
    main()
