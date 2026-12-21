"""Automated pytest suite for retail-bi-excel-pack."""

import sys
from pathlib import Path
from openpyxl import load_workbook

PROJ_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))

from build_retail_bi_pack import build_pack  # noqa: E402


def test_build_retail_bi_pack_end_to_end(tmp_path):
    metrics = build_pack(
        data_dir=tmp_path / "data",
        output_dir=tmp_path / "output",
        figures_dir=tmp_path / "figures",
        reports_dir=tmp_path / "reports",
        demo_path=tmp_path / "demo.html",
        seed=42,
    )
    assert metrics["summary"]["orders_count"] > 2000
    assert metrics["summary"]["gross_margin_pct"] > 20.0
    assert metrics["summary"]["margin_spread_pp"] >= 5.0

    xlsx_path = tmp_path / "output" / "Retail_Executive_KPI_Pack.xlsx"
    assert xlsx_path.exists() and xlsx_path.stat().st_size > 5000
    wb = load_workbook(xlsx_path, data_only=False)
    expected_sheets = {
        "Resumen_Ejecutivo",
        "Mensual_vs_Presupuesto",
        "Pareto_Productos",
        "Calidad_Datos",
        "Fact_Ventas",
        "Dim_Presupuesto",
    }
    assert expected_sheets.issubset(set(wb.sheetnames))

    ws_exec = wb["Resumen_Ejecutivo"]
    assert len(ws_exec._charts) >= 2
    assert len(ws_exec.conditional_formatting) >= 1
    assert len(wb["Mensual_vs_Presupuesto"].conditional_formatting) >= 1
    assert len(wb["Pareto_Productos"].conditional_formatting) >= 1

    formulas = [
        str(ws_exec["A5"].value),
        str(ws_exec["E5"].value),
        str(ws_exec["C10"].value),
        str(wb["Calidad_Datos"]["C2"].value),
    ]
    assert formulas[0].startswith("=SUM(")
    assert formulas[1].startswith("=IFERROR(")
    assert formulas[2].startswith("=SUMIFS(")
    assert formulas[3].startswith("=COUNTBLANK(")

    pdf_path = tmp_path / "reports" / "Resumen_Ejecutivo_Retail_BI.pdf"
    assert pdf_path.exists() and pdf_path.stat().st_size > 1500
    assert pdf_path.read_bytes().startswith(b"%PDF-1.4")

    for p in (
        tmp_path / "output" / "bi_metrics.json",
        tmp_path / "figures" / "revenue_vs_budget.svg",
        tmp_path / "figures" / "region_margin_mix.svg",
        tmp_path / "figures" / "pareto_abc_profit.svg",
        tmp_path / "demo.html",
    ):
        assert p.exists() and p.stat().st_size > 200
