"""Automated pytest suite for Credit Scoring System."""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJ_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))

from credit_scoring_system import (  # noqa: E402
    ModelMonitor,
    aplicar_guardrails_multinivel,
    calcular_metricas_avanzadas,
    calcular_psi,
    calcular_scorecard,
    calcular_woe_iv,
    evaluar_solicitante_completo,
    generate_synthetic_applicants,
    run_credit_pipeline,
)


def test_psi_identical_shifted_and_outliers():
    rng = np.random.default_rng(42)
    base = rng.normal(100.0, 15.0, size=1000)
    same = rng.normal(100.0, 15.0, size=1000)
    shifted = rng.normal(140.0, 15.0, size=1000)
    with_outliers = np.concatenate([same, [5000.0, -5000.0]])

    assert calcular_psi(base, base) < 1e-6
    assert calcular_psi(base, same) < 0.05
    assert calcular_psi(base, shifted) > 0.25
    assert np.isfinite(calcular_psi(base, with_outliers))

    mon = ModelMonitor(pd.DataFrame({"x": base}))
    assert mon.calcular_psi_variable(base, base) < 1e-6
    assert mon.calcular_psi_variable(base, shifted) > 0.25


def test_scorecard_monotonicity_and_bounds():
    probs = np.array([0.0, 0.01, 0.05, 0.20, 0.50, 0.90, 1.0])
    scores = calcular_scorecard(probs)
    assert np.all(scores >= 300.0) and np.all(scores <= 850.0)
    # Higher default probability strictly yields lower or equal credit score
    assert np.all(np.diff(scores) <= 0.0)


def test_woe_iv_and_guardrails():
    df = generate_synthetic_applicants(n_samples=300, seed=42)
    iv, woe_tbl = calcular_woe_iv(df, "dti_ratio", "default")
    assert iv >= 0.0 and "woe" in woe_tbl.columns

    clean_row = {
        "num_defaults_historicos": 0, "disponible_mensual": 2500.0, "proposito": "Vivienda",
        "num_creditos_activos": 2, "dti_ratio": 20.0, "cur_ratio": 15.0, "edad": 35,
        "meses_desde_ultimo_default": 999, "max_dias_mora_12m": 0, "consultas_ultimos_6m": 1,
        "num_rechazos_previos": 0, "puntualidad_ratio": 1.0, "antiguedad_laboral_meses": 60,
    }
    assert aplicar_guardrails_multinivel(clean_row, 580.0, nivel="ALTO")["aprobado"] is True
    assert aplicar_guardrails_multinivel(clean_row, 420.0, nivel="CRITICO")["aprobado"] is False

    bad_row = dict(clean_row, disponible_mensual=-100.0)
    res_bad = aplicar_guardrails_multinivel(bad_row, 600.0, nivel="CRITICO")
    assert res_bad["aprobado"] is False
    assert any("Capacidad de pago negativa" in r for r in res_bad["rechazos"])


def test_metrics_and_single_applicant_no_detail():
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.7, 0.3, 0.9])
    m = calcular_metricas_avanzadas(y_true, y_prob, (y_prob >= 0.5).astype(int), "Test")
    assert m["AUC"] == 1.0 and m["KS"] == 1.0

    # Dummy model for single-applicant evaluation with mostrar_detalle=False
    class DummyModel:
        def predict_proba(self, X):
            return np.tile([0.92, 0.08], (len(X), 1))

    app_data = {
        "edad": 40, "ingreso_mensual": 9000, "antiguedad_laboral_meses": 84,
        "dependientes": 1, "educacion": "Universitario", "estado_civil": "Casado",
        "tipo_empleo": "Dependiente", "tipo_vivienda": "Propia", "ciudad_tier": 1,
        "deuda_mensual": 1500, "limite_credito_total": 50000, "saldo_revolvente": 5000,
        "num_creditos_activos": 2, "num_creditos_cerrados": 3, "consultas_recientes": 0,
        "consultas_ultimos_6m": 1, "meses_desde_ultimo_default": 999,
        "meses_desde_primer_credito": 120, "num_defaults_historicos": 0,
        "pagos_puntuales_ultimo_año": 12, "max_dias_mora_12m": 0, "num_rechazos_previos": 0,
        "monto_solicitado": 20000, "plazo_meses": 36, "proposito": "Vivienda",
        "saldo_cuenta_ahorro": 15000, "tiene_cuenta_nomina": 1, "antiguedad_cuenta_meses": 72,
    }
    res = evaluar_solicitante_completo(
        app_data, DummyModel(), ["edad", "dti_ratio"], pd.Series({"edad": 35.0, "dti_ratio": 25.0}),
        mostrar_detalle=False,
    )
    assert res["clasificacion"] == "Muy Bajo Riesgo"
    assert res["aprobado"] is True


def test_credit_pipeline_fast_smoke(tmp_path):
    res = run_credit_pipeline(fast=True, seed=42, output_dir=tmp_path)
    out_json = tmp_path / "credit_scoring_metrics.json"
    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["metadata"]["n_train"] + loaded["metadata"]["n_val"] + loaded["metadata"]["n_test"] == 1500
    assert loaded["rentabilidad"]["economic_capital"] >= 0.0
    assert "Logistic Regression" in res["metricas_modelos"]
