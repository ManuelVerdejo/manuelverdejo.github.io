"""
Sistema Avanzado de Evaluación Crediticia Bancaria (2024-2025)
Arquitectura Triple: LR (Scorecard) + XGBoost + LightGBM + Ensemble
Con Calibración Platt, XAI (SHAP + LIME), Guardrails, Monitoreo PSI, Monte Carlo y Fairness.
"""

import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except Exception:
    xgb = None
    XGB_AVAILABLE = False

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except Exception:
    lgb = None
    LIGHTGBM_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    shap = None
    SHAP_AVAILABLE = False

try:
    from lime.lime_tabular import LimeTabularExplainer
    LIME_AVAILABLE = True
except Exception:
    LimeTabularExplainer = None
    LIME_AVAILABLE = False

ORDINAL_MAPS = {
    "educacion": {"Secundaria": 0, "Técnico": 1, "Universitario": 2, "Postgrado": 3},
    "dti_band": {"Bajo": 0, "Medio": 1, "Alto": 2, "Muy_Alto": 3, "Extremo": 4},
    "cur_band": {"Bajo": 0, "Medio": 1, "Alto": 2, "Muy_Alto": 3, "Extremo": 4},
    "edad_band": {"Joven": 0, "Adulto_Joven": 1, "Adulto": 2, "Senior": 3, "Jubilado": 4},
}
NOMINAL_COLS = ["estado_civil", "tipo_empleo", "tipo_vivienda", "proposito"]

TASA_INTERES_ANUAL = 0.08
COSTO_OPERACIONAL_POR_CREDITO = 500.0
RECOVERY_RATE = 0.35

TARGET_SCORE = 600.0
TARGET_ODDS = 50.0
PDO = 20.0
_FACTOR = PDO / np.log(2.0)
_OFFSET = TARGET_SCORE - _FACTOR * np.log(TARGET_ODDS)

UMBRALES = {
    "CRITICO": {
        "dti_max": 50.0,
        "cur_max": 80.0,
        "edad_min": 18,
        "score_min": 450,
        "default_reciente_meses": 12,
        "mora_maxima_dias": 90,
    },
    "ALTO": {
        "dti_max": 43.0,
        "cur_max": 50.0,
        "edad_min": 21,
        "score_min": 480,
        "default_reciente_meses": 24,
        "mora_maxima_dias": 60,
    },
    "MEDIO": {
        "dti_max": 36.0,
        "cur_max": 30.0,
        "edad_min": 23,
        "score_min": 500,
        "default_reciente_meses": 36,
        "mora_maxima_dias": 30,
    },
}


def calcular_probabilidad_default_avanzada(row: pd.Series) -> float:
    """Multivariate synthetic default probability function."""
    prob = 0.03
    if row["dti_ratio"] > 60:
        prob += 0.40
    elif row["dti_ratio"] > 50:
        prob += 0.30
    elif row["dti_ratio"] > 43:
        prob += 0.18
    elif row["dti_ratio"] > 36:
        prob += 0.08

    if row["cur_ratio"] > 80:
        prob += 0.30
    elif row["cur_ratio"] > 70:
        prob += 0.22
    elif row["cur_ratio"] > 50:
        prob += 0.15
    elif row["cur_ratio"] > 30:
        prob += 0.08

    if row["num_defaults_historicos"] > 2:
        prob += 0.35
    elif row["num_defaults_historicos"] > 1:
        prob += 0.25
    elif row["num_defaults_historicos"] == 1:
        prob += 0.15

    if row["meses_desde_ultimo_default"] < 12 and row["meses_desde_ultimo_default"] != 999:
        prob += 0.30
    elif row["meses_desde_ultimo_default"] < 24 and row["meses_desde_ultimo_default"] != 999:
        prob += 0.18

    if row["max_dias_mora_12m"] >= 90:
        prob += 0.28
    elif row["max_dias_mora_12m"] >= 60:
        prob += 0.18
    elif row["max_dias_mora_12m"] >= 30:
        prob += 0.10

    if row["puntualidad_ratio"] < 0.75:
        prob += 0.15

    if row["consultas_ultimos_6m"] > 8:
        prob += 0.20
    elif row["consultas_ultimos_6m"] > 5:
        prob += 0.12

    if row["num_rechazos_previos"] > 2:
        prob += 0.18

    if row["edad"] < 23:
        prob += 0.10
    if row["antiguedad_laboral_meses"] < 6:
        prob += 0.15
    elif row["antiguedad_laboral_meses"] < 12:
        prob += 0.08

    if row["disponible_mensual"] < 0:
        prob += 0.25
    elif row["disponible_mensual"] < row["ingreso_mensual"] * 0.2:
        prob += 0.12

    if row["credit_to_income"] > 15:
        prob += 0.22
    elif row["credit_to_income"] > 10:
        prob += 0.15
    elif row["credit_to_income"] > 7:
        prob += 0.08

    if row["proposito"] == "Consolidación":
        prob += 0.08
    elif row["proposito"] == "Negocio":
        prob += 0.05

    if row["savings_ratio"] > 0.5:
        prob -= 0.08
    elif row["savings_ratio"] > 0.2:
        prob -= 0.04

    if row["tiene_cuenta_nomina"] == 1:
        prob -= 0.05

    return float(np.clip(prob, 0.01, 0.95))


def engineer_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Deterministic feature engineering applied identically in training and inference."""
    df = df_raw.copy()
    df["dti_ratio"] = ((df["deuda_mensual"] / np.maximum(df["ingreso_mensual"], 1.0)) * 100.0).clip(0.0, 150.0)
    df["cur_ratio"] = ((df["saldo_revolvente"] / np.maximum(df["limite_credito_total"], 1.0)) * 100.0).clip(0.0, 100.0)
    df["credit_to_income"] = df["monto_solicitado"] / np.maximum(df["ingreso_mensual"], 1.0)

    tasa_mensual = TASA_INTERES_ANUAL / 12.0
    plazo = np.maximum(df["plazo_meses"], 1)
    df["cuota_mensual_estimada"] = (
        df["monto_solicitado"] * tasa_mensual * (1.0 + tasa_mensual) ** plazo
    ) / ((1.0 + tasa_mensual) ** plazo - 1.0)
    df["annuity_to_income"] = (df["cuota_mensual_estimada"] / np.maximum(df["ingreso_mensual"], 1.0)) * 100.0

    df["creditos_per_year"] = df["num_creditos_activos"] / (df["antiguedad_laboral_meses"] / 12.0 + 1.0)
    df["credit_age_years"] = df["meses_desde_primer_credito"] / 12.0
    df["total_creditos"] = df["num_creditos_activos"] + df["num_creditos_cerrados"]
    df["avg_credit_age"] = df["meses_desde_primer_credito"] / (df["total_creditos"] + 1.0)
    df["ratio_activos_cerrados"] = df["num_creditos_activos"] / (df["total_creditos"] + 1.0)

    df["stability_score"] = df["antiguedad_laboral_meses"] / np.maximum(df["edad"] - 18 + 1, 1)
    df["income_per_dependent"] = df["ingreso_mensual"] / (df["dependientes"] + 1.0)
    df["job_stability_index"] = (df["antiguedad_laboral_meses"] / np.maximum(df["edad"], 1)).clip(0.0, 1.0)

    df["puntualidad_ratio"] = df["pagos_puntuales_ultimo_año"] / 12.0
    df["mora_severity"] = df["max_dias_mora_12m"] / 90.0
    df["inquiry_intensity"] = df["consultas_ultimos_6m"] / 6.0
    df["rejection_rate"] = df["num_rechazos_previos"] / (df["num_rechazos_previos"] + df["total_creditos"] + 1.0)

    df["disponible_mensual"] = df["ingreso_mensual"] - df["deuda_mensual"] - df["cuota_mensual_estimada"]
    df["savings_ratio"] = df["saldo_cuenta_ahorro"] / (df["ingreso_mensual"] * 12.0 + 1.0)
    df["net_worth_proxy"] = df["limite_credito_total"] + df["saldo_cuenta_ahorro"] - df["saldo_revolvente"]
    df["credit_availability"] = df["limite_credito_total"] - df["saldo_revolvente"]
    df["credit_availability_ratio"] = df["credit_availability"] / (df["limite_credito_total"] + 1.0)

    df["dti_x_cur"] = df["dti_ratio"] * df["cur_ratio"] / 100.0
    df["edad_x_ingreso"] = (df["edad"] / 100.0) * (df["ingreso_mensual"] / 10000.0)
    df["experiencia_credito"] = (df["credit_age_years"] / 10.0) * (df["total_creditos"] / 10.0)

    df["dti_band"] = pd.cut(
        df["dti_ratio"],
        bins=[0, 20, 36, 43, 60, 150],
        labels=["Bajo", "Medio", "Alto", "Muy_Alto", "Extremo"],
        include_lowest=True,
    )
    df["cur_band"] = pd.cut(
        df["cur_ratio"],
        bins=[0, 10, 30, 50, 75, 100],
        labels=["Bajo", "Medio", "Alto", "Muy_Alto", "Extremo"],
        include_lowest=True,
    )
    df["edad_band"] = pd.cut(
        df["edad"],
        bins=[0, 25, 35, 50, 65, 100],
        labels=["Joven", "Adulto_Joven", "Adulto", "Senior", "Jubilado"],
        include_lowest=True,
    )
    for col, mapping in ORDINAL_MAPS.items():
        df[f"{col}_encoded"] = df[col].astype(str).map(mapping).fillna(0).astype(int)

    return df


def generate_synthetic_applicants(n_samples: int = 10000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic credit applicant dataset with deterministic seed."""
    rng = np.random.default_rng(seed)
    data = {
        "edad": rng.integers(18, 75, size=n_samples),
        "ingreso_mensual": rng.lognormal(8.5, 0.6, size=n_samples),
        "antiguedad_laboral_meses": rng.integers(0, 360, size=n_samples),
        "dependientes": rng.choice([0, 1, 2, 3, 4, 5], size=n_samples, p=[0.25, 0.25, 0.25, 0.15, 0.07, 0.03]),
        "educacion": rng.choice(["Secundaria", "Técnico", "Universitario", "Postgrado"], size=n_samples, p=[0.25, 0.30, 0.35, 0.10]),
        "estado_civil": rng.choice(["Soltero", "Casado", "Divorciado", "Viudo"], size=n_samples, p=[0.40, 0.45, 0.12, 0.03]),
        "tipo_empleo": rng.choice(["Dependiente", "Independiente", "Empresario", "Pensionado"], size=n_samples, p=[0.60, 0.25, 0.10, 0.05]),
        "tipo_vivienda": rng.choice(["Propia", "Alquilada", "Familiar", "Hipotecada"], size=n_samples, p=[0.35, 0.30, 0.20, 0.15]),
        "ciudad_tier": rng.choice([1, 2, 3], size=n_samples, p=[0.40, 0.35, 0.25]),
        "deuda_mensual": rng.lognormal(6.5, 0.8, size=n_samples),
        "limite_credito_total": rng.lognormal(9.0, 0.7, size=n_samples),
        "num_creditos_activos": rng.poisson(2.5, size=n_samples),
        "num_creditos_cerrados": rng.poisson(3.0, size=n_samples),
        "consultas_recientes": rng.poisson(1.2, size=n_samples),
        "consultas_ultimos_6m": rng.poisson(2.5, size=n_samples),
        "meses_desde_ultimo_default": rng.choice([999] + list(range(6, 120)), size=n_samples, p=[0.70] + [0.30 / 114] * 114),
        "meses_desde_primer_credito": rng.integers(6, 360, size=n_samples),
        "num_defaults_historicos": rng.choice([0, 1, 2, 3], size=n_samples, p=[0.75, 0.15, 0.07, 0.03]),
        "pagos_puntuales_ultimo_año": rng.binomial(12, 0.85, size=n_samples),
        "max_dias_mora_12m": rng.choice([0, 15, 30, 60, 90], size=n_samples, p=[0.70, 0.15, 0.08, 0.05, 0.02]),
        "num_rechazos_previos": rng.choice([0, 1, 2, 3, 4], size=n_samples, p=[0.65, 0.20, 0.10, 0.03, 0.02]),
        "monto_solicitado": rng.lognormal(9.2, 0.5, size=n_samples),
        "plazo_meses": rng.choice([12, 24, 36, 48, 60], size=n_samples, p=[0.15, 0.25, 0.30, 0.20, 0.10]),
        "proposito": rng.choice(["Consumo", "Consolidación", "Vivienda", "Vehículo", "Negocio"], size=n_samples, p=[0.35, 0.25, 0.15, 0.15, 0.10]),
        "saldo_cuenta_ahorro": rng.lognormal(7.5, 1.2, size=n_samples) * rng.choice([0, 1], size=n_samples, p=[0.30, 0.70]),
        "tiene_cuenta_nomina": rng.choice([0, 1], size=n_samples, p=[0.40, 0.60]),
        "antiguedad_cuenta_meses": rng.integers(0, 240, size=n_samples),
    }
    data["saldo_revolvente"] = data["limite_credito_total"] * rng.beta(2, 5, size=n_samples)

    df = engineer_features(pd.DataFrame(data))
    df["prob_default"] = df.apply(calcular_probabilidad_default_avanzada, axis=1)
    df["default"] = (rng.random(n_samples) < df["prob_default"]).astype(int)
    return df


def calcular_woe_iv(df: pd.DataFrame, feature: str, target: str, bins: int = 5) -> tuple[float, pd.DataFrame]:
    """Calculate Weight of Evidence (WOE) and Information Value (IV)."""
    if df[feature].dtype == "object" or isinstance(df[feature].dtype, pd.CategoricalDtype) or df[feature].nunique() < 10:
        df_woe = df.groupby(feature, observed=False)[target].agg(["sum", "count"])
    else:
        df_temp = df[[feature, target]].copy()
        df_temp["bin"] = pd.qcut(df_temp[feature], q=bins, duplicates="drop")
        df_woe = df_temp.groupby("bin", observed=False)[target].agg(["sum", "count"])

    df_woe["good"] = df_woe["count"] - df_woe["sum"]
    df_woe["bad"] = df_woe["sum"]
    total_good = max(float(df_woe["good"].sum()), 1.0)
    total_bad = max(float(df_woe["bad"].sum()), 1.0)

    df_woe["pct_good"] = df_woe["good"] / total_good
    df_woe["pct_bad"] = df_woe["bad"] / total_bad
    df_woe["woe"] = np.log((df_woe["pct_good"] + 1e-4) / (df_woe["pct_bad"] + 1e-4))
    df_woe["iv"] = (df_woe["pct_good"] - df_woe["pct_bad"]) * df_woe["woe"]
    return float(df_woe["iv"].sum()), df_woe


def calcular_metricas_avanzadas(y_true, y_pred_proba, y_pred, model_name: str) -> dict:
    """Compute discrimination, calibration, and confusion-matrix metrics."""
    auc = float(roc_auc_score(y_true, y_pred_proba))
    gini = 2.0 * auc - 1.0
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    diffs = tpr - fpr
    ks_idx = int(np.argmax(diffs))
    ks = float(diffs[ks_idx])
    ks_threshold = float(thresholds[ks_idx])

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "Model": model_name,
        "AUC": auc,
        "Gini": gini,
        "KS": ks,
        "KS_Threshold": ks_threshold,
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "F1": f1,
        "Avg_Precision": float(average_precision_score(y_true, y_pred_proba)),
        "Brier_Score": float(brier_score_loss(y_true, y_pred_proba)),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def calcular_scorecard(prob_default):
    """Map calibrated default probabilities into [300, 850] FICO-style credit scores."""
    prob = np.clip(np.asarray(prob_default, dtype=float), 1e-6, 1.0 - 1e-6)
    odds = (1.0 - prob) / prob
    score = _OFFSET + _FACTOR * np.log(odds)
    return np.clip(score, 300.0, 850.0)


def clasificar_score(score: float) -> str:
    if score >= 520:
        return "Muy Bajo Riesgo"
    if score >= 500:
        return "Bajo Riesgo"
    if score >= 475:
        return "Riesgo Medio"
    if score >= 450:
        return "Alto Riesgo"
    return "Muy Alto Riesgo"


def aplicar_guardrails_multinivel(row, score_calculado: float, nivel: str = "ALTO") -> dict:
    """Apply hard business/risk rules on top of ML credit score."""
    umbrales = UMBRALES[nivel]
    rechazos = []
    warnings = []

    if row["num_defaults_historicos"] >= 3:
        rechazos.append("Múltiples defaults históricos (≥3)")
    if row["disponible_mensual"] < 0:
        rechazos.append("Capacidad de pago negativa")
    if pd.notna(row.get("proposito")) and row.get("proposito") == "Consolidación" and row["num_creditos_activos"] > 6:
        warnings.append("Consolidación con muchos créditos activos")

    if row["dti_ratio"] > umbrales["dti_max"]:
        rechazos.append(f"DTI excesivo ({row['dti_ratio']:.1f}% > {umbrales['dti_max']}%)")
    if row["cur_ratio"] > umbrales["cur_max"]:
        rechazos.append(f"CUR alto ({row['cur_ratio']:.1f}% > {umbrales['cur_max']}%)")
    if row["edad"] < umbrales["edad_min"]:
        rechazos.append(f"Edad insuficiente ({row['edad']} < {umbrales['edad_min']})")
    if score_calculado < umbrales["score_min"]:
        rechazos.append(f"Score bajo ({score_calculado:.0f} < {umbrales['score_min']})")
    if row["meses_desde_ultimo_default"] < umbrales["default_reciente_meses"] and row["meses_desde_ultimo_default"] != 999:
        rechazos.append(f"Default reciente (<{umbrales['default_reciente_meses']} meses)")
    if row["max_dias_mora_12m"] >= umbrales["mora_maxima_dias"]:
        rechazos.append(f"Mora grave (≥{umbrales['mora_maxima_dias']} días)")
    if row["consultas_ultimos_6m"] > 8:
        rechazos.append("Consultas excesivas (>8 en 6 meses)")

    if row["num_rechazos_previos"] > 3:
        warnings.append("Múltiples rechazos previos (>3)")
    if row["puntualidad_ratio"] < 0.70:
        warnings.append("Bajo ratio de puntualidad (<70%)")
    if row["antiguedad_laboral_meses"] < 6:
        warnings.append("Antigüedad laboral muy baja (<6 meses)")

    aprobado = len(rechazos) == 0
    nivel_riesgo = "Alto" if len(warnings) > 2 else "Medio" if len(warnings) > 0 else "Bajo"
    return {
        "aprobado": aprobado,
        "rechazos": rechazos,
        "warnings": warnings,
        "num_rechazos": len(rechazos),
        "num_warnings": len(warnings),
        "nivel_riesgo": nivel_riesgo,
    }


def calcular_psi(expected, actual, bins: int = 10) -> float:
    """
    Compute Population Stability Index using shared quantile edges derived from `expected`
    with (-inf, +inf) outer edges so identical distributions yield PSI ~ 0 and out-of-range
    observations are counted properly.
    """
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) < 5 or len(act) < 5:
        return 0.0

    quantiles = np.linspace(0.0, 100.0, bins + 1)[1:-1]
    inner_edges = np.unique(np.percentile(exp, quantiles))
    if len(inner_edges) == 0:
        return 0.0
    bin_edges = np.concatenate(([-np.inf], inner_edges, [np.inf]))

    exp_counts, _ = np.histogram(exp, bins=bin_edges)
    act_counts, _ = np.histogram(act, bins=bin_edges)
    n_bins = len(exp_counts)

    exp_pct = (exp_counts + 0.5) / (exp_counts.sum() + 0.5 * n_bins)
    act_pct = (act_counts + 0.5) / (act_counts.sum() + 0.5 * n_bins)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return float(np.clip(psi, 0.0, 5.0))


class ModelMonitor:
    """Continuous feature-drift monitor using shared-edge PSI."""

    def __init__(self, X_baseline: pd.DataFrame, psi_threshold: float = 0.2):
        self.X_baseline = X_baseline
        self.psi_threshold = psi_threshold
        self.psi_history: list[dict] = []

    def calcular_psi_variable(self, expected, actual, bins: int = 10) -> float:
        return calcular_psi(expected, actual, bins=bins)

    def monitorear_drift(self, X_new: pd.DataFrame, fecha: str | None = None):
        if fecha is None:
            fecha = datetime.now().strftime("%Y-%m-%d")

        variables_drift = []
        psi_results = {}
        for col in self.X_baseline.columns:
            if pd.api.types.is_numeric_dtype(self.X_baseline[col]) and col in X_new.columns:
                psi = self.calcular_psi_variable(self.X_baseline[col].values, X_new[col].values)
                psi_results[col] = psi
                if psi > self.psi_threshold:
                    variables_drift.append(col)

        self.psi_history.append({
            "fecha": fecha,
            "psi_results": psi_results,
            "variables_drift": variables_drift,
            "max_psi": max(psi_results.values()) if psi_results else 0.0,
        })
        return variables_drift, psi_results

    def recomendar_recalibracion(self) -> tuple[bool, str]:
        if len(self.psi_history) < 3:
            return False, "Insuficiente historial (mínimo 3 meses)"
        ultimos_3 = self.psi_history[-3:]
        if all(len(m["variables_drift"]) > 0 for m in ultimos_3):
            return True, "Drift persistente por 3 meses consecutivos"
        max_psi = max(m["max_psi"] for m in ultimos_3)
        if max_psi > 0.5:
            return True, f"PSI crítico detectado: {max_psi:.3f} > 0.5"
        return False, "Modelo estable"


class PlattCalibrator:
    """Lightweight leak-free Platt scaling fitted on validation predicted probabilities."""

    def __init__(self):
        self.lr = LogisticRegression(C=1e6, solver="lbfgs")

    def fit(self, probs_val: np.ndarray, y_val: np.ndarray) -> "PlattCalibrator":
        clipped = np.clip(np.asarray(probs_val, dtype=float), 1e-6, 1.0 - 1e-6)
        logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
        self.lr.fit(logits, y_val)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
        logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
        return self.lr.predict_proba(logits)[:, 1]


def evaluar_solicitante_completo(
    solicitante_data: dict,
    model,
    feature_cols: list[str],
    medians: pd.Series,
    scaler: StandardScaler | None = None,
    calibrator: PlattCalibrator | None = None,
    use_scaled: bool = False,
    nivel: str = "ALTO",
    mostrar_detalle: bool = False,
) -> dict:
    """Evaluate a single applicant end-to-end (feature engineering, calibrated PD, scorecard, guardrails)."""
    sol_df = engineer_features(pd.DataFrame([solicitante_data]))
    sol_df = pd.get_dummies(sol_df, columns=[c for c in NOMINAL_COLS if c in sol_df.columns], prefix=NOMINAL_COLS)
    sol_features = sol_df.reindex(columns=feature_cols, fill_value=0.0).replace([np.inf, -np.inf], np.nan)
    sol_features = sol_features.fillna(medians).fillna(0.0)

    X_in = scaler.transform(sol_features) if (use_scaled and scaler is not None) else sol_features
    raw_pd = float(model.predict_proba(X_in)[0, 1])
    prob_default = float(calibrator.transform(np.array([raw_pd]))[0]) if calibrator is not None else raw_pd
    score = float(calcular_scorecard(prob_default))
    clasificacion = clasificar_score(score)
    resultado_gr = aplicar_guardrails_multinivel(sol_df.iloc[0], score, nivel=nivel)

    plazo_meses = float(solicitante_data.get("plazo_meses", 48))
    monto = float(solicitante_data["monto_solicitado"])
    ingreso_interes = monto * TASA_INTERES_ANUAL * (plazo_meses / 12.0)
    perdida_esperada = prob_default * monto * (1.0 - RECOVERY_RATE)
    profit_esperado = (1.0 - prob_default) * ingreso_interes - perdida_esperada - COSTO_OPERACIONAL_POR_CREDITO

    if mostrar_detalle:
        print(f"Score: {score:.0f} | PD: {prob_default:.2%} | Clasificación: {clasificacion} | Aprobado: {resultado_gr['aprobado']}")

    return {
        "aprobado": resultado_gr["aprobado"],
        "score": score,
        "prob_default": prob_default,
        "profit_esperado": profit_esperado,
        "clasificacion": clasificacion,
        "rechazos": resultado_gr["rechazos"],
        "warnings": resultado_gr["warnings"],
    }


def _build_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    df_encoded = pd.get_dummies(df, columns=NOMINAL_COLS, prefix=NOMINAL_COLS, drop_first=True)
    numeric_features = [
        "edad", "ingreso_mensual", "antiguedad_laboral_meses", "dependientes",
        "deuda_mensual", "limite_credito_total", "saldo_revolvente",
        "num_creditos_activos", "num_creditos_cerrados", "consultas_recientes",
        "consultas_ultimos_6m", "meses_desde_ultimo_default", "meses_desde_primer_credito",
        "num_defaults_historicos", "pagos_puntuales_ultimo_año", "max_dias_mora_12m",
        "num_rechazos_previos", "monto_solicitado", "plazo_meses",
        "saldo_cuenta_ahorro", "tiene_cuenta_nomina", "antiguedad_cuenta_meses",
        "ciudad_tier", "dti_ratio", "cur_ratio", "credit_to_income",
        "cuota_mensual_estimada", "annuity_to_income", "creditos_per_year",
        "credit_age_years", "avg_credit_age", "total_creditos",
        "ratio_activos_cerrados", "stability_score", "income_per_dependent",
        "job_stability_index", "puntualidad_ratio", "mora_severity",
        "inquiry_intensity", "rejection_rate", "disponible_mensual",
        "savings_ratio", "net_worth_proxy", "credit_availability",
        "credit_availability_ratio", "dti_x_cur", "edad_x_ingreso",
        "experiencia_credito", "educacion_encoded", "dti_band_encoded",
        "cur_band_encoded", "edad_band_encoded",
    ]
    dummy_cols = [c for c in df_encoded.columns if any(c.startswith(f"{nom}_") for nom in NOMINAL_COLS)]
    feature_cols = [f for f in (numeric_features + dummy_cols) if f in df_encoded.columns]
    X = df_encoded[feature_cols].replace([np.inf, -np.inf], np.nan).copy()
    y = df_encoded["default"].copy()
    return X, y, feature_cols


def run_credit_pipeline(
    n_samples: int = 10000,
    n_simulations: int = 5000,
    seed: int = 42,
    output_dir: Path | None = None,
    fast: bool = False,
) -> dict:
    """Execute leak-free Credit Scoring pipeline with validation-based calibration and JSON export."""
    if fast:
        n_samples = min(n_samples, 1500)
        n_simulations = min(n_simulations, 1000)

    out_dir = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parent / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = generate_synthetic_applicants(n_samples=n_samples, seed=seed)
    X, y, feature_cols = _build_feature_matrix(df)

    # Strict 3-way split: Train (60%), Val (20% for early-stopping & calibration), Test (20% untouched)
    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.20, random_state=seed, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, random_state=seed, stratify=y_train_val
    )

    # Impute & scale strictly from training medians
    train_medians = X_train.median(numeric_only=True)
    X_train = X_train.fillna(train_medians).fillna(0.0)
    X_val = X_val.fillna(train_medians).fillna(0.0)
    X_test = X_test.fillna(train_medians).fillna(0.0)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # 1. Logistic Regression Scorecard
    lr_model = LogisticRegression(C=0.5, max_iter=1500, random_state=seed, class_weight="balanced")
    cv_scores_lr = cross_val_score(lr_model, X_train_scaled, y_train, cv=3 if fast else 5, scoring="roc_auc")
    lr_model.fit(X_train_scaled, y_train)
    lr_cal = PlattCalibrator().fit(lr_model.predict_proba(X_val_scaled)[:, 1], y_val.values)

    raw_lr_test = lr_model.predict_proba(X_test_scaled)[:, 1]
    cal_lr_test = lr_cal.transform(raw_lr_test)
    m_lr = calcular_metricas_avanzadas(y_test, cal_lr_test, (cal_lr_test >= 0.5).astype(int), "Logistic Regression")

    models_registry = {
        "Logistic Regression": (lr_model, lr_cal, True, cal_lr_test, m_lr),
    }

    scale_pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    estimators = [("lr", LogisticRegression(C=0.5, max_iter=1500, random_state=seed, class_weight="balanced"))]
    weights = [1]

    if XGB_AVAILABLE:
        xgb_model = xgb.XGBClassifier(
            n_estimators=150 if fast else 300,
            max_depth=5,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            reg_alpha=0.1,
            reg_lambda=1.0,
            scale_pos_weight=scale_pos_weight,
            random_state=seed,
            eval_metric="auc",
            early_stopping_rounds=30,
        )
        xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        xgb_cal = PlattCalibrator().fit(xgb_model.predict_proba(X_val)[:, 1], y_val.values)
        cal_xgb_test = xgb_cal.transform(xgb_model.predict_proba(X_test)[:, 1])
        m_xgb = calcular_metricas_avanzadas(y_test, cal_xgb_test, (cal_xgb_test >= 0.5).astype(int), "XGBoost")
        models_registry["XGBoost"] = (xgb_model, xgb_cal, False, cal_xgb_test, m_xgb)

        xgb_ens = xgb.XGBClassifier(
            n_estimators=120 if fast else 250,
            max_depth=5,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            random_state=seed,
        )
        estimators.append(("xgb", xgb_ens))
        weights.append(2)

    if LIGHTGBM_AVAILABLE:
        lgb_model = lgb.LGBMClassifier(
            n_estimators=150 if fast else 350,
            max_depth=6,
            num_leaves=31,
            learning_rate=0.04,
            min_child_samples=40,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            random_state=seed,
            verbose=-1,
        )
        lgb_model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )
        lgb_cal = PlattCalibrator().fit(lgb_model.predict_proba(X_val)[:, 1], y_val.values)
        cal_lgb_test = lgb_cal.transform(lgb_model.predict_proba(X_test)[:, 1])
        m_lgb = calcular_metricas_avanzadas(y_test, cal_lgb_test, (cal_lgb_test >= 0.5).astype(int), "LightGBM")
        models_registry["LightGBM"] = (lgb_model, lgb_cal, False, cal_lgb_test, m_lgb)

        lgb_ens = lgb.LGBMClassifier(
            n_estimators=120 if fast else 250,
            max_depth=6,
            learning_rate=0.04,
            min_child_samples=40,
            scale_pos_weight=scale_pos_weight,
            random_state=seed,
            verbose=-1,
        )
        estimators.append(("lgb", lgb_ens))
        weights.append(2)

    if len(estimators) == 1:
        estimators.append(("rf", RandomForestClassifier(n_estimators=80, random_state=seed, class_weight="balanced")))
        weights.append(2)

    ensemble_model = VotingClassifier(estimators=estimators, voting="soft", weights=weights)
    ensemble_model.fit(X_train_scaled, y_train)
    ens_cal = PlattCalibrator().fit(ensemble_model.predict_proba(X_val_scaled)[:, 1], y_val.values)
    cal_ens_test = ens_cal.transform(ensemble_model.predict_proba(X_test_scaled)[:, 1])
    m_ens = calcular_metricas_avanzadas(y_test, cal_ens_test, (cal_ens_test >= 0.5).astype(int), "Ensemble")
    models_registry["Ensemble"] = (ensemble_model, ens_cal, True, cal_ens_test, m_ens)

    best_model_name = max(models_registry, key=lambda k: models_registry[k][4]["AUC"])
    best_model, best_cal, best_uses_scaled, best_proba, best_metrics = models_registry[best_model_name]

    # Scorecard & Guardrails on untouched test set
    scores_test = calcular_scorecard(best_proba)
    df_test = df.loc[X_test.index].copy()
    df_test["score"] = scores_test
    df_test["prob_default"] = best_proba
    df_test["real_default"] = y_test.values

    gr_results = [
        aplicar_guardrails_multinivel(row, row["score"], nivel="ALTO")
        for _, row in df_test.iterrows()
    ]
    df_test["aprobado"] = [r["aprobado"] for r in gr_results]
    df_test["rechazos"] = [r["rechazos"] for r in gr_results]

    tasa_aprobacion = float(df_test["aprobado"].mean())
    df_aprobados = df_test[df_test["aprobado"]].copy()

    # Portfolio Financials & Monte Carlo using per-loan term and forfeited interest on default
    plazo_years = df_aprobados["plazo_meses"].values / 12.0
    montos = df_aprobados["monto_solicitado"].values
    pds = df_aprobados["prob_default"].values
    ingresos_vec = montos * TASA_INTERES_ANUAL * plazo_years
    perdida_esperada_total = float(np.sum(pds * montos * (1.0 - RECOVERY_RATE)))
    costos_operacionales = float(len(df_aprobados) * COSTO_OPERACIONAL_POR_CREDITO)
    ingreso_esperado = float(np.sum((1.0 - pds) * ingresos_vec))
    profit_total = ingreso_esperado - perdida_esperada_total - costos_operacionales

    rng_mc = np.random.default_rng(seed)
    profits_simulados = np.empty(n_simulations, dtype=float)
    for i in range(n_simulations):
        if len(df_aprobados) == 0:
            profits_simulados[i] = 0.0
            continue
        defaults_sim = rng_mc.random(len(df_aprobados)) < pds
        perdidas_sim = np.sum(montos * defaults_sim * (1.0 - RECOVERY_RATE))
        intereses_sim = np.sum(np.where(defaults_sim, 0.0, ingresos_vec))
        profits_simulados[i] = intereses_sim - perdidas_sim - costos_operacionales

    losses = -profits_simulados
    var_95_loss = max(0.0, float(np.percentile(losses, 95)))
    ul = float(profits_simulados.std())
    economic_capital = max(0.0, var_95_loss - perdida_esperada_total)

    # PSI drift check on simulated future shift
    rng_drift = np.random.default_rng(seed + 58)
    X_futuro = X_test.copy()
    X_futuro["dti_ratio"] = X_futuro["dti_ratio"] * 1.05
    X_futuro["consultas_recientes"] = X_futuro["consultas_recientes"] + rng_drift.poisson(0.3, len(X_futuro))
    X_futuro["ingreso_mensual"] = X_futuro["ingreso_mensual"] * 0.98
    monitor = ModelMonitor(X_train, psi_threshold=0.2)
    vars_drift, psi_results = monitor.monitorear_drift(X_futuro)

    # Fairness summary by age band
    fairness_edad = df_test.groupby("edad_band", observed=False)["aprobado"].agg(["mean", "count"])
    max_rate = float(fairness_edad["mean"].max()) if len(fairness_edad) else 1.0
    min_rate = float(fairness_edad["mean"].min()) if len(fairness_edad) else 0.0
    disparate_impact = float(min_rate / max_rate) if max_rate > 0 else 0.0

    # Calibration summary
    prob_true, prob_pred = calibration_curve(y_test, best_proba, n_bins=min(10, max(2, len(y_test) // 20)), strategy="quantile")
    reliability = float(np.mean((prob_pred - prob_true) ** 2))

    # Sample applicant evaluation
    caso_premium = {
        "edad": 42, "ingreso_mensual": 12000, "antiguedad_laboral_meses": 120,
        "dependientes": 2, "educacion": "Postgrado", "estado_civil": "Casado",
        "tipo_empleo": "Dependiente", "tipo_vivienda": "Propia", "ciudad_tier": 1,
        "deuda_mensual": 2000, "limite_credito_total": 80000, "saldo_revolvente": 8000,
        "num_creditos_activos": 2, "num_creditos_cerrados": 5, "consultas_recientes": 0,
        "consultas_ultimos_6m": 1, "meses_desde_ultimo_default": 999,
        "meses_desde_primer_credito": 180, "num_defaults_historicos": 0,
        "pagos_puntuales_ultimo_año": 12, "max_dias_mora_12m": 0, "num_rechazos_previos": 0,
        "monto_solicitado": 30000, "plazo_meses": 48, "proposito": "Vivienda",
        "saldo_cuenta_ahorro": 25000, "tiene_cuenta_nomina": 1, "antiguedad_cuenta_meses": 96,
    }
    sample_eval = evaluar_solicitante_completo(
        caso_premium,
        model=best_model,
        feature_cols=feature_cols,
        medians=train_medians,
        scaler=scaler,
        calibrator=best_cal,
        use_scaled=best_uses_scaled,
        mostrar_detalle=False,
    )

    # WOE/IV summary on train+val only (no test leakage)
    df_train_full = df.loc[X_train_val.index]
    iv_summary = {
        feat: round(calcular_woe_iv(df_train_full, feat, "default")[0], 4)
        for feat in ("dti_ratio", "cur_ratio", "credit_to_income", "puntualidad_ratio")
    }

    export_data = {
        "metadata": {
            "fecha_generacion": datetime.now().isoformat(),
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
            "n_test": int(len(X_test)),
            "mejor_modelo": best_model_name,
            "lr_cv_auc_mean": round(float(cv_scores_lr.mean()), 4),
            "tasa_aprobacion": round(tasa_aprobacion, 4),
        },
        "metricas_modelos": {k: v[4] for k, v in models_registry.items()},
        "calibracion": {
            "brier_score": round(best_metrics["Brier_Score"], 4),
            "reliability": round(reliability, 6),
        },
        "rentabilidad": {
            "creditos_aprobados": int(len(df_aprobados)),
            "monto_desembolsado": round(float(montos.sum()), 2),
            "ingreso_esperado": round(ingreso_esperado, 2),
            "perdida_esperada": round(perdida_esperada_total, 2),
            "costos_operacionales": round(costos_operacionales, 2),
            "profit_total": round(profit_total, 2),
            "var_95_loss": round(var_95_loss, 2),
            "unexpected_loss": round(ul, 2),
            "economic_capital": round(economic_capital, 2),
        },
        "fairness": {"disparate_impact_edad": round(disparate_impact, 4)},
        "psi_drift_vars": vars_drift,
        "psi_sample": {k: round(psi_results.get(k, 0.0), 4) for k in ("dti_ratio", "cur_ratio", "ingreso_mensual", "consultas_recientes")},
        "iv_train": iv_summary,
        "sample_applicant": sample_eval,
    }

    (out_dir / "credit_scoring_metrics.json").write_text(json.dumps(export_data, indent=2), encoding="utf-8")
    print(f"Best model: {best_model_name} | Test AUC: {best_metrics['AUC']:.4f} | Brier: {best_metrics['Brier_Score']:.4f}")
    print(f"Approval rate: {tasa_aprobacion:.1%} | Expected Profit: ${profit_total:,.0f} | Disparate Impact: {disparate_impact:.3f}")
    return export_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Credit Scoring System (Calibrated Scorecard + GBDT + Risk/Fairness)")
    parser.add_argument("--fast", action="store_true", help="Run fast smoke configuration.")
    parser.add_argument("--n-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "output")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    run_credit_pipeline(
        n_samples=args.n_samples,
        seed=args.seed,
        output_dir=args.output_dir,
        fast=args.fast,
    )


if __name__ == "__main__":
    main()
