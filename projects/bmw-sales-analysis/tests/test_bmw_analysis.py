"""Automated pytest suite for BMW Sales Analysis."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJ_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))

from bmw_sales_analysis import (  # noqa: E402
    compute_depreciation_correlations,
    compute_price_elasticity,
    generar_informe_final,
    limpiar_datos,
    prediccion_precios,
    prediccion_ventas,
)


def _make_sample_df(n: int = 100, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "Model": rng.choice(["X5", "3 Series", "i4", "<script>alert(1)</script>"], size=n),
        "Year": rng.choice([2015, 2018, 2021, 2024], size=n),
        "Region": rng.choice(["Europe", "North America", "Asia"], size=n),
        "Color": rng.choice(["Black", "White", "Blue"], size=n),
        "Fuel_Type": rng.choice(["Hybrid", "Electric", "Petrol"], size=n),
        "Transmission": rng.choice(["Automatic", "Manual"], size=n),
        "Engine_Size_L": rng.uniform(1.5, 4.4, size=n),
        "Mileage_KM": rng.uniform(5000, 180000, size=n),
        "Price_USD": rng.uniform(30000, 110000, size=n),
        "Sales_Volume": rng.integers(50, 500, size=n),
    })


def test_clean_data_edge_cases():
    df = _make_sample_df(40)
    df.loc[0, "Engine_Size_L"] = 0.0
    df.loc[1, "Year"] = np.nan
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    cleaned = limpiar_datos(df)
    assert len(cleaned) == 40
    assert cleaned["Price_per_Liter"].isna().sum() == 0
    assert cleaned["Vehicle_Age"].min() == 0


def test_paired_depreciation_and_elasticity():
    df = limpiar_datos(_make_sample_df(80))
    df.loc[0, "Mileage_KM"] = np.nan  # single-column NaN must not break pearsonr
    rates = compute_depreciation_correlations(df)
    assert len(rates) > 0
    assert all(np.isfinite(r["Correlation"]) for r in rates)
    assert np.isfinite(compute_price_elasticity(df))


def test_onehot_pipelines_and_escaped_report(tmp_path):
    df = limpiar_datos(_make_sample_df(100))
    res_p = prediccion_precios(df, output_root=tmp_path, fast=True)
    res_s = prediccion_ventas(df, output_root=tmp_path, fast=True)
    assert "Linear Regression" in res_p and "Random Forest" in res_p
    assert "Random Forest (Sales)" in res_s

    txt_path, html_path = generar_informe_final(df, res_p, res_s, output_root=tmp_path)
    html_text = html_path.read_text(encoding="utf-8")
    assert txt_path.exists() and html_path.exists()
    assert "<script>alert(1)</script>" not in html_text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_text
