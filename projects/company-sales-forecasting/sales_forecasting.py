"""
Enhanced time series forecasting pipeline
- Reproducible synthetic daily sales generation (no import-time side effects)
- Extended calendar, lag, and rolling feature engineering
- Train-only IQR outlier bounds & leak-free recursive XGBoost / Hybrid Prophet+XGBoost forecasting
- Guarded optional dependencies (Prophet, XGBoost, SHAP, statsmodels)
- CLI support (--output-dir, --seed, --split-date, --no-show, --verbose)
"""

import argparse
import logging
from pathlib import Path

import joblib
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
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except Exception:
    Prophet = None
    PROPHET_AVAILABLE = False

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except Exception:
    xgb = None
    XGB_AVAILABLE = False

try:
    from statsmodels.tsa.seasonal import seasonal_decompose
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    STATSMODELS_AVAILABLE = True
except Exception:
    seasonal_decompose = None
    plot_acf = None
    plot_pacf = None
    STATSMODELS_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    shap = None
    SHAP_AVAILABLE = False

RNG_SEED = 42
START_DATE = "2022-01-01"
END_DATE = "2024-12-31"
SPLIT_DATE = "2024-07-01"

PROPHET_PARAMS = {
    "yearly_seasonality": True,
    "weekly_seasonality": True,
    "daily_seasonality": False,
}

XGB_PARAM_DIST = {
    "n_estimators": [100, 200, 300],
    "learning_rate": [0.02, 0.05, 0.1],
    "max_depth": [3, 5, 6],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
}

logger = logging.getLogger("forecasting")


def ensure_datetime(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    df = df.copy()
    if not np.issubdtype(df[date_col].dtype, np.datetime64):
        df[date_col] = pd.to_datetime(df[date_col])
    return df


def save_fig(fig, fig_dir: Path, fname: str) -> Path:
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / fname
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    logger.info("Figura guardada en: %s", path)
    return path


def create_advanced_dummy_data(start_date: str, end_date: str, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    df = pd.DataFrame({"date": dates})
    n = len(df)

    trend = np.linspace(10, 300, n)
    weekly = 20 * np.sin(2 * np.pi * df["date"].dt.dayofweek / 7)
    yearly = 30 * np.cos(2 * np.pi * df["date"].dt.dayofyear / 365.25)
    noise = rng.normal(0, 8, n)

    marketing_spend = 12 + 8 * np.sin(2 * np.pi * np.arange(n) / 30.5) + rng.normal(0, 2, n)
    marketing_spend = np.clip(marketing_spend, 0, None)

    is_december_holiday = (df["date"].dt.month == 12) & (df["date"].dt.day >= 20)
    holiday_effect = is_december_holiday.astype(int) * 60

    n_promo = max(1, int(0.02 * n)) if n >= 50 else 0
    promo = np.zeros(n)
    if n_promo > 0:
        promo_days = rng.choice(n, size=n_promo, replace=False)
        promo[promo_days] = rng.uniform(30, 80, len(promo_days))

    sales = trend + weekly + yearly + 1.5 * marketing_spend + holiday_effect + promo + noise
    df["sales"] = np.maximum(0, sales).round().astype(int)
    df["marketing_spend"] = marketing_spend.round(2)

    n_outliers = max(1, int(0.01 * n)) if n >= 100 else 0
    if n_outliers > 0:
        outlier_idx = rng.choice(n, size=n_outliers, replace=False)
        df.loc[outlier_idx, "sales"] = (
            df.loc[outlier_idx, "sales"] * rng.uniform(2, 4, len(outlier_idx))
        ).astype(int)

    return df


def fit_iqr_bounds(df: pd.DataFrame, column: str, factor: float = 1.5) -> tuple[float, float]:
    """Fit IQR clipping bounds strictly on training data to avoid leakage."""
    q1 = float(df[column].quantile(0.25))
    q3 = float(df[column].quantile(0.75))
    iqr = q3 - q1
    return q1 - factor * iqr, q3 + factor * iqr


def apply_iqr_bounds(df: pd.DataFrame, column: str, bounds: tuple[float, float]) -> pd.DataFrame:
    df = df.copy()
    lower, upper = bounds
    n_outliers = int(((df[column] < lower) | (df[column] > upper)).sum())
    logger.info("Recortando %d outliers en '%s' a [%.2f, %.2f]", n_outliers, column, lower, upper)
    df[column] = np.clip(df[column], lower, upper)
    return df


def handle_outliers_iqr(df: pd.DataFrame, column: str) -> pd.DataFrame:
    bounds = fit_iqr_bounds(df, column)
    return apply_iqr_bounds(df, column, bounds)


def create_time_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    df = ensure_datetime(df, date_col).copy()
    df["day"] = df[date_col].dt.day
    df["dayofweek"] = df[date_col].dt.dayofweek
    df["is_weekend"] = df["dayofweek"].isin([5, 6]).astype(int)
    df["month"] = df[date_col].dt.month
    df["quarter"] = df[date_col].dt.quarter
    df["year"] = df[date_col].dt.year
    df["weekofyear"] = df[date_col].dt.isocalendar().week.astype(int)
    # Cyclic features (sin/cos) for periodic encoding without discontinuities
    df["sin_day"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["cos_day"] = np.cos(2 * np.pi * df["dayofweek"] / 7)
    df["sin_month"] = np.sin(2 * np.pi * (df["month"] - 1) / 12)
    df["cos_month"] = np.cos(2 * np.pi * (df["month"] - 1) / 12)
    return df


def create_lag_rolling_features(
    df: pd.DataFrame,
    target: str,
    lags=None,
    windows=None,
    drop_na: bool = True,
) -> pd.DataFrame:
    df = ensure_datetime(df, "date").sort_values("date").copy().set_index("date")
    lags = [7, 14, 28] if lags is None else lags
    windows = [7, 14] if windows is None else windows
    for lag in lags:
        df[f"{target}_lag_{lag}"] = df[target].shift(lag)
    for w in windows:
        df[f"{target}_roll_mean_{w}"] = df[target].shift(1).rolling(window=w).mean()
        df[f"{target}_roll_std_{w}"] = df[target].shift(1).rolling(window=w).std()
    if drop_na:
        df = df.dropna()
    return df.reset_index()


class ProphetModel:
    def __init__(self, params=None, holidays=None):
        if not PROPHET_AVAILABLE:
            raise ImportError("prophet is required for ProphetModel")
        params = params or {}
        self.model = Prophet(**{**PROPHET_PARAMS, **params}, holidays=holidays)
        self.fitted = False

    def add_regressor(self, name, **kwargs):
        self.model.add_regressor(name, **kwargs)

    def fit(self, df: pd.DataFrame):
        logger.info("Entrenando Prophet...")
        self.model.fit(df)
        self.fitted = True
        return self

    def predict(self, future_df: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted:
            raise RuntimeError("Prophet no está entrenado")
        return self.model.predict(future_df)


class XGBoostModel:
    def __init__(self, target_col: str = "sales", seed: int = RNG_SEED):
        self.target_col = target_col
        self.seed = seed
        self.model = None
        self.features = None

    def _prepare(self, df: pd.DataFrame, drop_na: bool = True) -> pd.DataFrame:
        df = ensure_datetime(df, "date").copy()
        df = create_time_features(df)
        df = create_lag_rolling_features(df, self.target_col, drop_na=drop_na)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if self.target_col not in numeric_cols:
            raise ValueError(f"Target '{self.target_col}' no está presente en columnas numéricas")
        return df

    def fit(self, df_train: pd.DataFrame, n_iter: int = 12):
        if not XGB_AVAILABLE:
            raise ImportError("xgboost is required for XGBoostModel")
        logger.info("Entrenando XGBoost con RandomizedSearchCV (TimeSeriesSplit)...")
        df_train_prepared = self._prepare(df_train, drop_na=True)
        X = df_train_prepared.drop(columns=[self.target_col, "date"])
        y = df_train_prepared[self.target_col]
        self.features = X.columns.tolist()

        tscv = TimeSeriesSplit(n_splits=3)
        xgb_est = xgb.XGBRegressor(objective="reg:squarederror", n_jobs=-1, random_state=self.seed)

        search = RandomizedSearchCV(
            estimator=xgb_est,
            param_distributions=XGB_PARAM_DIST,
            n_iter=n_iter,
            cv=tscv,
            scoring="neg_mean_absolute_error",
            verbose=0,
            random_state=self.seed,
        )
        search.fit(X, y)
        self.model = search.best_estimator_
        logger.info("Mejores hiperparámetros XGBoost: %s", search.best_params_)
        return self

    def predict(self, df_test: pd.DataFrame, df_train_history: pd.DataFrame) -> pd.DataFrame:
        """Recursive multi-step forecasting: never accesses ground-truth test target values."""
        if self.model is None or self.features is None:
            raise RuntimeError("XGBoostModel no está entrenado o cargado correctamente")

        hist = ensure_datetime(df_train_history, "date").sort_values("date").copy()
        test_sorted = ensure_datetime(df_test, "date").sort_values("date").copy()
        test_dates = set(test_sorted["date"])

        # Keep last 45 rows of history (enough for max lag 28 + rolling 14)
        buffer = hist.tail(45).copy()
        preds_records = []

        for _, row in test_sorted.iterrows():
            next_row = row.drop(labels=[self.target_col], errors="ignore").to_dict()
            next_row[self.target_col] = 0.0
            step_df = pd.concat([buffer, pd.DataFrame([next_row])], ignore_index=True)
            step_prep = self._prepare(step_df, drop_na=False)
            X_step = step_prep.iloc[[-1]][self.features]
            y_hat = float(self.model.predict(X_step)[0])
            if self.target_col == "sales":
                y_hat = max(0.0, y_hat)
            next_row[self.target_col] = y_hat
            buffer = pd.concat([buffer.tail(44), pd.DataFrame([next_row])], ignore_index=True)
            if row["date"] in test_dates:
                preds_records.append({"date": row["date"], "prediction": y_hat})

        return pd.DataFrame(preds_records).set_index("date")

    def build_test_features(self, df_test: pd.DataFrame, df_train_history: pd.DataFrame) -> pd.DataFrame:
        """Reconstruct recursive feature matrix for SHAP/explainability without target leakage."""
        preds = self.predict(df_test, df_train_history)
        test_with_preds = ensure_datetime(df_test, "date").sort_values("date").copy()
        test_with_preds[self.target_col] = preds["prediction"].values
        combined = pd.concat([ensure_datetime(df_train_history, "date").tail(45), test_with_preds], ignore_index=True)
        prep = self._prepare(combined, drop_na=False)
        mask = prep["date"].isin(set(test_with_preds["date"]))
        return prep.loc[mask, self.features]

    def save(self, path: Path | str):
        payload = {
            "model": self.model,
            "features": self.features,
            "target_col": self.target_col,
            "seed": self.seed,
        }
        joblib.dump(payload, path)
        logger.info("XGBoost guardado en: %s", path)

    def load(self, path: Path | str):
        payload = joblib.load(path)
        self.model = payload["model"]
        self.features = payload["features"]
        self.target_col = payload.get("target_col", "sales")
        self.seed = payload.get("seed", RNG_SEED)
        logger.info("XGBoost cargado desde: %s", path)
        return self


class HybridProphetXGB:
    """Prophet predice tendencia+estacionalidad; XGBoost modela residuos con variables exógenas."""

    def __init__(self, seed: int = RNG_SEED):
        self.seed = seed
        self.prophet = ProphetModel()
        self.xgb = XGBoostModel(target_col="residual", seed=seed)
        self.prophet_train_forecast = None
        self.has_marketing = False

    def fit(self, df_train: pd.DataFrame):
        logger.info("Entrenando modelo híbrido (Prophet + XGBoost sobre residuos)")
        self.has_marketing = "marketing_spend" in df_train.columns
        cols_p = ["ds", "y"] + (["marketing_spend"] if self.has_marketing else [])
        df_p = df_train.rename(columns={"date": "ds", "sales": "y"})[cols_p].copy()
        if self.has_marketing:
            self.prophet.add_regressor("marketing_spend")
        self.prophet.fit(df_p)

        pred_cols = ["ds"] + (["marketing_spend"] if self.has_marketing else [])
        forecast_train = self.prophet.predict(df_p[pred_cols])
        df_train_res = df_train.copy().reset_index(drop=True)
        df_train_res["residual"] = df_train_res["sales"].values - forecast_train["yhat"].values
        self.prophet_train_forecast = forecast_train

        res_cols = ["date", "residual"] + (["marketing_spend"] if self.has_marketing else [])
        self.xgb.fit(df_train_res[res_cols], n_iter=10)
        return self

    def predict(self, df_test: pd.DataFrame, df_train: pd.DataFrame) -> pd.DataFrame:
        pred_cols = ["ds"] + (["marketing_spend"] if self.has_marketing else [])
        df_test_p = df_test.rename(columns={"date": "ds"})[pred_cols].copy()
        prophet_forecast = self.prophet.predict(df_test_p)

        df_train_res = df_train.copy().reset_index(drop=True)
        df_train_res["residual"] = df_train_res["sales"].values - self.prophet_train_forecast["yhat"].values

        res_cols = ["date", "residual"] + (["marketing_spend"] if self.has_marketing else [])
        df_test_for_xgb = df_test.copy()
        df_test_for_xgb["residual"] = 0.0
        xgb_res_preds = self.xgb.predict(df_test_for_xgb[res_cols], df_train_res[res_cols])

        final = prophet_forecast[["ds", "yhat"]].copy()
        final.index = pd.to_datetime(final["ds"])
        xgb_res_preds = xgb_res_preds.reindex(index=final.index)

        final["residual_pred"] = xgb_res_preds["prediction"].values
        final["prediction"] = np.maximum(0.0, final["yhat"].values + final["residual_pred"].values)
        results = final[["prediction"]].copy()
        results.index.name = "date"
        return results


def metrics_table(y_true: pd.Series, y_pred: pd.Series) -> dict:
    y_true, y_pred = y_true.align(y_pred, join="inner")
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.asarray(y_pred, dtype=float)
    nz_mask = np.abs(y_arr) > 1e-9
    mape = float(np.mean(np.abs((y_arr[nz_mask] - p_arr[nz_mask]) / y_arr[nz_mask])) * 100.0) if nz_mask.any() else np.nan
    denom = np.abs(y_arr) + np.abs(p_arr)
    smape_mask = denom > 1e-9
    smape = (
        float(np.mean(2.0 * np.abs(y_arr[smape_mask] - p_arr[smape_mask]) / denom[smape_mask]) * 100.0)
        if smape_mask.any()
        else 0.0
    )
    return {"MAE": mae, "RMSE": rmse, "MAPE(%)": mape, "sMAPE(%)": smape}


def plot_comparison(y_true: pd.Series, predictions: dict, fig_dir: Path, title: str = "Comparativa de modelos", show: bool = False):
    if not MATPLOTLIB_AVAILABLE:
        return
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(y_true.index, y_true.values, label="Real", linewidth=2, color="black")
    for name, pred in predictions.items():
        ax.plot(pred.index, pred.values, label=name)
    ax.set_title(title)
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Ventas")
    ax.legend()
    save_fig(fig, fig_dir, "comparison.png")
    if show:
        plt.show()
    plt.close(fig)


def plot_decomposition(series: pd.Series, fig_dir: Path, model: str = "additive", show: bool = False):
    if not MATPLOTLIB_AVAILABLE or not STATSMODELS_AVAILABLE or len(series) < 4:
        return
    period = min(365, max(2, len(series) // 2))
    res = seasonal_decompose(series, model=model, period=period)
    fig = res.plot()
    save_fig(fig, fig_dir, "decomposition.png")
    if show:
        plt.show()
    plt.close(fig)


def plot_residuals(y_true: pd.Series, y_pred: pd.Series, name: str, fig_dir: Path, show: bool = False):
    if not MATPLOTLIB_AVAILABLE:
        return
    res = (y_true - y_pred).dropna()
    fig, axes = plt.subplots(1, 4 if STATSMODELS_AVAILABLE else 2, figsize=(20, 4))
    axes[0].plot(res)
    axes[0].set_title(f"Residuales {name} (tiempo)")
    axes[1].hist(res, bins=30)
    axes[1].set_title("Histograma residuales")
    if STATSMODELS_AVAILABLE and len(res) > 3:
        max_lags = max(1, min(40, len(res) // 2 - 1))
        plot_acf(res, ax=axes[2], lags=max_lags)
        axes[2].set_title("ACF residuales")
        plot_pacf(res, ax=axes[3], lags=max_lags, method="ywm")
        axes[3].set_title("PACF residuales")
    save_fig(fig, fig_dir, f"residuals_{name}.png")
    if show:
        plt.show()
    plt.close(fig)


def plot_feature_importance(xgb_model, feature_names, fig_dir: Path, top_n: int = 20, show: bool = False):
    if not XGB_AVAILABLE or not MATPLOTLIB_AVAILABLE:
        return
    try:
        importances = getattr(xgb_model, "feature_importances_", None)
        if importances is None:
            return
        imp_df = pd.DataFrame({"feature": feature_names, "importance": importances}).sort_values(
            "importance", ascending=True
        ).tail(top_n)
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(imp_df["feature"], imp_df["importance"], color="#2563eb")
        ax.set_title("Importancia de Variables (XGBoost)")
        ax.set_xlabel("Gain / Importance")
        save_fig(fig, fig_dir, "xgb_feature_importance.png")
        if show:
            plt.show()
        plt.close(fig)
    except Exception as exc:
        logger.warning("No se pudo generar feature importance: %s", exc)


def bootstrap_prediction_intervals(
    residuals: np.ndarray,
    point_preds: np.ndarray,
    alpha: float = 0.05,
    n_boot: int = 1000,
    seed: int = RNG_SEED,
):
    """Build empirical prediction intervals by bootstrapping training/in-sample residuals."""
    rng = np.random.default_rng(seed)
    sims = np.zeros((n_boot, len(point_preds)))
    for i in range(n_boot):
        sampled = rng.choice(residuals, size=len(point_preds), replace=True)
        sims[i] = point_preds + sampled
    lower = np.percentile(sims, 100 * alpha / 2, axis=0)
    upper = np.percentile(sims, 100 * (1 - alpha / 2), axis=0)
    return lower, upper


def run_pipeline(
    output_dir: Path | None = None,
    seed: int = RNG_SEED,
    split_date: str = SPLIT_DATE,
    show: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    out_root = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parent
    model_dir = out_root / "models"
    fig_dir = out_root / "figures"
    reports_dir = out_root / "reports"
    for p in (model_dir, fig_dir, reports_dir):
        p.mkdir(parents=True, exist_ok=True)

    if SEABORN_AVAILABLE:
        sns.set_style("whitegrid")
    df = create_advanced_dummy_data(START_DATE, END_DATE, seed=seed)

    split_dt = pd.to_datetime(split_date)
    raw_train = df[df["date"] < split_dt].reset_index(drop=True)
    test_df = df[df["date"] >= split_dt].reset_index(drop=True)

    # Fit IQR clipping strictly on train_df; evaluate against raw unclipped test y_true
    iqr_bounds = fit_iqr_bounds(raw_train, "sales")
    train_df = apply_iqr_bounds(raw_train, "sales", iqr_bounds)
    y_true = test_df.set_index("date")["sales"]

    predictions = {}
    df_metrics = []

    if PROPHET_AVAILABLE:
        pmodel = ProphetModel()
        pmodel.add_regressor("marketing_spend")
        pmodel.fit(train_df.rename(columns={"date": "ds", "sales": "y"})[["ds", "y", "marketing_spend"]])
        future = test_df[["date", "marketing_spend"]].rename(columns={"date": "ds"})
        prophet_preds = pmodel.predict(future).set_index("ds")["yhat"].rename_axis("date")
        predictions["Prophet"] = prophet_preds
        df_metrics.append({"model": "Prophet", **metrics_table(y_true, prophet_preds)})
        joblib.dump(pmodel.model, model_dir / "prophet_model.joblib")

    if XGB_AVAILABLE:
        xmodel = XGBoostModel(target_col="sales", seed=seed)
        xmodel.fit(train_df, n_iter=10)
        xgb_preds = xmodel.predict(test_df[["date", "marketing_spend"]], train_df[["date", "sales", "marketing_spend"]])
        predictions["XGBoost"] = xgb_preds["prediction"]
        df_metrics.append({"model": "XGBoost", **metrics_table(y_true, xgb_preds["prediction"])})
        xmodel.save(model_dir / "xgb_model.joblib")
        plot_feature_importance(xmodel.model, xmodel.features, fig_dir, show=show)

        if SHAP_AVAILABLE:
            try:
                X_test_shap = xmodel.build_test_features(
                    test_df[["date", "marketing_spend"]],
                    train_df[["date", "sales", "marketing_spend"]],
                )
                explainer = shap.Explainer(xmodel.model)
                shap_values = explainer(X_test_shap)
                shap.summary_plot(shap_values, X_test_shap, show=False)
                plt.tight_layout()
                plt.savefig(fig_dir / "shap_summary.png", dpi=150)
                plt.close()
            except Exception as exc:
                logger.warning("SHAP summary falló: %s", exc)

    if PROPHET_AVAILABLE and XGB_AVAILABLE:
        hybrid = HybridProphetXGB(seed=seed)
        hybrid.fit(train_df)
        hybrid_preds = hybrid.predict(test_df[["date", "marketing_spend"]], train_df[["date", "sales", "marketing_spend"]])
        predictions["Hybrid"] = hybrid_preds["prediction"]
        df_metrics.append({"model": "Hybrid", **metrics_table(y_true, hybrid_preds["prediction"])})
        joblib.dump(hybrid, model_dir / "hybrid_model.joblib")

    metrics_df = pd.DataFrame(df_metrics).set_index("model") if df_metrics else pd.DataFrame()
    if not metrics_df.empty:
        metrics_df.to_csv(reports_dir / "model_metrics.csv")
        if verbose:
            logger.info("\n%s", metrics_df.to_string())

        plot_comparison(y_true, predictions, fig_dir, show=show)
        plot_decomposition(df.set_index("date")["sales"], fig_dir, show=show)
        for name, pred in predictions.items():
            plot_residuals(y_true, pred, name, fig_dir, show=show)

        preds_dict = {"y_true": y_true}
        for name, pred in predictions.items():
            preds_dict[name.lower()] = pred.reindex(y_true.index).values
        pd.DataFrame(preds_dict, index=y_true.index).to_csv(reports_dir / "predictions.csv")

    return metrics_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline de forecasting Prophet + XGBoost")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--seed", type=int, default=RNG_SEED)
    parser.add_argument("--split-date", type=str, default=SPLIT_DATE)
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    run_pipeline(
        output_dir=args.output_dir,
        seed=args.seed,
        split_date=args.split_date,
        show=False,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
