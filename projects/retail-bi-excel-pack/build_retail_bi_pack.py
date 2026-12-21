"""Build Retail Executive KPI Pack: real formula-driven XLSX, 1-page PDF, SVGs & interactive HTML."""

from __future__ import annotations

import html
import json
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
FIGURES_DIR = BASE_DIR / "figures"
REPORTS_DIR = BASE_DIR / "reports"
POWERBI_DIR = BASE_DIR / "powerbi"


def generate_retail_data(data_dir: Path = DATA_DIR, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Generate clean Iberian Retail P&L star-schema CSV datasets (2024–2025)."""
    rng = np.random.default_rng(seed)
    data_dir.mkdir(parents=True, exist_ok=True)

    regions = [
        ("Madrid", 1.24),
        ("Cataluna", 1.18),
        ("Andalucia", 1.05),
        ("Levante", 0.90),
        ("Norte", 0.78),
    ]
    stores = []
    sid = 1
    for reg, weight in regions:
        n_st = 3 if reg in ("Madrid", "Cataluna") else 2
        for k in range(1, n_st + 1):
            stores.append({
                "store_id": f"ST-{sid:02d}",
                "region": reg,
                "store_name": f"{reg} {k}",
                "format": "Flagship" if k == 1 else "Estándar",
                "weight": weight / n_st,
            })
            sid += 1
    df_tiendas = pd.DataFrame(stores)

    cat_spec = [
        ("Electronica", 185.0, 0.24, [1.0, 0.85, 1.15, 0.75, 0.92]),
        ("Hogar", 72.0, 0.42, [1.0, 0.90, 0.82, 1.08, 0.95]),
        ("Moda", 58.0, 0.56, [1.0, 1.12, 0.78, 0.94]),
        ("Deportes", 84.0, 0.45, [1.0, 0.88, 1.05, 0.90]),
    ]
    prod_rows = []
    sku_idx = 1
    for cat, base_p, margin_target, mults in cat_spec:
        for i, m in enumerate(mults, start=1):
            price = round(base_p * m, 2)
            cost = round(price * (1.0 - margin_target) * float(rng.uniform(0.96, 1.04)), 2)
            prod_rows.append({
                "sku": f"SKU-{sku_idx:03d}",
                "producto": f"{cat} Pro {i}",
                "categoria": cat,
                "precio_lista_eur": price,
                "coste_unitario_eur": cost,
            })
            sku_idx += 1
    df_productos = pd.DataFrame(prod_rows)

    months = pd.date_range("2024-01-01", "2025-12-01", freq="MS")
    store_weights = df_tiendas["weight"].to_numpy()
    store_weights = store_weights / store_weights.sum()

    # Zipf-like skew across SKUs so Pareto ABC tiers are meaningful
    sku_weights = np.array([1.0 / ((i + 1.2) ** 0.95) for i in range(len(df_productos))])
    sku_weights /= sku_weights.sum()

    sales_rows = []
    order_id = 10000
    for m_idx, dt in enumerate(months):
        season = 1.0 + 0.16 * np.sin((m_idx - 2) * np.pi / 6.0)
        if dt.month in (11, 12):
            season += 0.22
        yoy_growth = 1.08 if dt.year == 2025 else 1.0
        n_orders = int(round(132 * season * yoy_growth))
        ym = dt.strftime("%Y-%m")

        for _ in range(n_orders):
            order_id += 1
            st_row = df_tiendas.iloc[int(rng.choice(len(df_tiendas), p=store_weights))]
            pr_row = df_productos.iloc[int(rng.choice(len(df_productos), p=sku_weights))]
            units = int(rng.choice([1, 2, 3, 4], p=[0.58, 0.25, 0.12, 0.05]))
            disc = float(rng.choice([0.0, 0.05, 0.10, 0.15], p=[0.60, 0.18, 0.14, 0.08]))
            day = int(rng.integers(1, 28))
            fecha = f"{ym}-{day:02d}"
            net_rev = round(units * float(pr_row["precio_lista_eur"]) * (1.0 - disc), 2)
            cogs = round(units * float(pr_row["coste_unitario_eur"]), 2)
            gp = round(net_rev - cogs, 2)
            is_ret = int(rng.random() < (0.048 if pr_row["categoria"] == "Moda" else 0.022))

            sales_rows.append({
                "order_id": order_id,
                "fecha": fecha,
                "anio": int(dt.year),
                "mes": ym,
                "store_id": str(st_row["store_id"]),
                "region": str(st_row["region"]),
                "sku": str(pr_row["sku"]),
                "categoria": str(pr_row["categoria"]),
                "unidades": units,
                "precio_unitario_eur": float(pr_row["precio_lista_eur"]),
                "descuento_pct": disc,
                "ingreso_neto_eur": net_rev,
                "coste_total_eur": cogs,
                "beneficio_bruto_eur": gp,
                "es_devolucion": is_ret,
            })
    df_ventas = pd.DataFrame(sales_rows)

    # Budget targets slightly noisy around actuals so variance tells a realistic story
    reg_monthly = df_ventas.groupby(["mes", "anio", "region"])["ingreso_neto_eur"].sum().reset_index()
    bud_rows = []
    for _, r in reg_monthly.iterrows():
        mult = float(rng.uniform(0.92, 1.07))
        if r["region"] == "Levante":
            mult = float(rng.uniform(1.01, 1.11))  # Levante slightly below plan
        elif r["region"] == "Madrid":
            mult = float(rng.uniform(0.91, 0.99))  # Madrid slightly above plan
        bud_rows.append({
            "mes": str(r["mes"]),
            "anio": int(r["anio"]),
            "region": str(r["region"]),
            "presupuesto_eur": round(float(r["ingreso_neto_eur"]) * mult, 2),
        })
    df_presupuesto = pd.DataFrame(bud_rows)

    df_tiendas.drop(columns=["weight"]).to_csv(data_dir / "dim_tiendas.csv", index=False)
    df_productos.to_csv(data_dir / "dim_productos.csv", index=False)
    df_ventas.to_csv(data_dir / "fact_ventas.csv", index=False)
    df_presupuesto.to_csv(data_dir / "dim_presupuesto.csv", index=False)

    return {
        "ventas": df_ventas,
        "presupuesto": df_presupuesto,
        "productos": df_productos,
        "tiendas": df_tiendas.drop(columns=["weight"]),
    }


def _build_excel_workbook(data: dict[str, pd.DataFrame], out_xlsx: Path) -> None:
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()

    # Palette & Styles
    dark_fill = PatternFill("solid", fgColor="0F172A")
    sub_fill = PatternFill("solid", fgColor="F1F5F9")
    kpi_fill = PatternFill("solid", fgColor="F8FAFC")
    pass_fill = PatternFill("solid", fgColor="DCFCE7")
    hdr_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    title_font = Font(name="Calibri", size=15, bold=True, color="0F172A")
    sec_font = Font(name="Calibri", size=11, bold=True, color="0F172A")
    kpi_lbl_font = Font(name="Calibri", size=9, bold=True, color="64748B")
    kpi_val_font = Font(name="Calibri", size=14, bold=True, color="0F172A")
    body_font = Font(name="Calibri", size=10, color="1E293B")
    thin = Side(border_style="thin", color="CBD5E1")
    box_border = Border(left=thin, right=thin, top=thin, bottom=thin)

    df_v = data["ventas"]
    df_b = data["presupuesto"]
    df_p = data["productos"]
    n_v = len(df_v) + 1
    n_b = len(df_b) + 1

    # Sheet 1: Resumen_Ejecutivo
    ws_exec = wb.active
    ws_exec.title = "Resumen_Ejecutivo"
    ws_exec.views.sheetView[0].showGridLines = False

    ws_exec["A1"] = "Retail Iberia — Executive KPI & P&L Pack (2024–2025)"
    ws_exec["A1"].font = title_font
    ws_exec["A2"] = "Modelo con fórmulas Excel dinámicas (SUMIFS / IFERROR / COUNTIFS), Pareto ABC y control de calidad."
    ws_exec["A2"].font = Font(name="Calibri", size=10, color="475569")

    kpi_defs = [
        ("A", "B", "INGRESOS NETOS (EUR)", f"=SUM(Fact_Ventas!L2:L{n_v})", "#,##0 €"),
        ("C", "D", "BENEFICIO BRUTO (EUR)", f"=SUM(Fact_Ventas!N2:N{n_v})", "#,##0 €"),
        ("E", "F", "MARGEN BRUTO %", "=IFERROR(C5/A5,0)", "0.0%"),
        ("G", "H", "DESVIACION VS PPT %", f"=IFERROR((A5-SUM(Dim_Presupuesto!D2:D{n_b}))/SUM(Dim_Presupuesto!D2:D{n_b}),0)", "+0.0%;-0.0%;0.0%"),
    ]
    for c1, c2, lbl, formula, numfmt in kpi_defs:
        ws_exec.merge_cells(f"{c1}4:{c2}4")
        ws_exec.merge_cells(f"{c1}5:{c2}5")
        ws_exec[f"{c1}4"] = lbl
        ws_exec[f"{c1}4"].font = kpi_lbl_font
        ws_exec[f"{c1}4"].fill = kpi_fill
        ws_exec[f"{c1}4"].alignment = Alignment(horizontal="center", vertical="center")
        ws_exec[f"{c1}5"] = formula
        ws_exec[f"{c1}5"].font = kpi_val_font
        ws_exec[f"{c1}5"].fill = kpi_fill
        ws_exec[f"{c1}5"].number_format = numfmt
        ws_exec[f"{c1}5"].alignment = Alignment(horizontal="center", vertical="center")
        for col in (c1, c2):
            ws_exec[f"{col}4"].border = box_border
            ws_exec[f"{col}5"].border = box_border
    ws_exec.row_dimensions[4].height = 20
    ws_exec.row_dimensions[5].height = 28

    # Regional P&L Table
    ws_exec["A8"] = "Resumen por Región"
    ws_exec["A8"].font = sec_font
    reg_headers = ["Región", "Pedidos", "Ingresos EUR", "Beneficio EUR", "Margen %", "Presupuesto EUR", "Var. %"]
    for idx, h in enumerate(reg_headers, start=1):
        cell = ws_exec.cell(row=9, column=idx, value=h)
        cell.font = hdr_font
        cell.fill = dark_fill
        cell.alignment = Alignment(horizontal="center" if idx > 1 else "left")

    regions = sorted(df_v["region"].unique())
    for i, reg in enumerate(regions, start=10):
        ws_exec.cell(i, 1, reg).font = body_font
        ws_exec.cell(i, 2, f"=COUNTIFS(Fact_Ventas!$F$2:$F${n_v},A{i})").number_format = "#,##0"
        ws_exec.cell(i, 3, f"=SUMIFS(Fact_Ventas!$L$2:$L${n_v},Fact_Ventas!$F$2:$F${n_v},A{i})").number_format = "#,##0 €"
        ws_exec.cell(i, 4, f"=SUMIFS(Fact_Ventas!$N$2:$N${n_v},Fact_Ventas!$F$2:$F${n_v},A{i})").number_format = "#,##0 €"
        ws_exec.cell(i, 5, f"=IFERROR(D{i}/C{i},0)").number_format = "0.0%"
        ws_exec.cell(i, 6, f"=SUMIFS(Dim_Presupuesto!$D$2:$D${n_b},Dim_Presupuesto!$C$2:$C${n_b},A{i})").number_format = "#,##0 €"
        ws_exec.cell(i, 7, f"=IFERROR((C{i}-F{i})/F{i},0)").number_format = "+0.0%;-0.0%;0.0%"
        for c in range(1, 8):
            ws_exec.cell(i, c).border = box_border

    # Category Summary Table
    cat_start = 10 + len(regions) + 2
    ws_exec.cell(cat_start - 1, 1, "Resumen por Categoría").font = sec_font
    cat_headers = ["Categoría", "Unidades", "Ingresos EUR", "Beneficio EUR", "Margen %", "Devoluciones", "Tasa Dev. %"]
    for idx, h in enumerate(cat_headers, start=1):
        cell = ws_exec.cell(row=cat_start, column=idx, value=h)
        cell.font = hdr_font
        cell.fill = dark_fill
        cell.alignment = Alignment(horizontal="center" if idx > 1 else "left")
    cats = sorted(df_v["categoria"].unique())
    for i, cat in enumerate(cats, start=cat_start + 1):
        ws_exec.cell(i, 1, cat).font = body_font
        ws_exec.cell(i, 2, f"=SUMIFS(Fact_Ventas!$I$2:$I${n_v},Fact_Ventas!$H$2:$H${n_v},A{i})").number_format = "#,##0"
        ws_exec.cell(i, 3, f"=SUMIFS(Fact_Ventas!$L$2:$L${n_v},Fact_Ventas!$H$2:$H${n_v},A{i})").number_format = "#,##0 €"
        ws_exec.cell(i, 4, f"=SUMIFS(Fact_Ventas!$N$2:$N${n_v},Fact_Ventas!$H$2:$H${n_v},A{i})").number_format = "#,##0 €"
        ws_exec.cell(i, 5, f"=IFERROR(D{i}/C{i},0)").number_format = "0.0%"
        ws_exec.cell(i, 6, f"=SUMIFS(Fact_Ventas!$O$2:$O${n_v},Fact_Ventas!$H$2:$H${n_v},A{i})").number_format = "#,##0"
        ws_exec.cell(i, 7, f"=IFERROR(F{i}/COUNTIFS(Fact_Ventas!$H$2:$H${n_v},A{i}),0)").number_format = "0.0%"
        for c in range(1, 8):
            ws_exec.cell(i, c).border = box_border

    for col_idx, width in enumerate([18, 12, 16, 16, 12, 17, 12, 12], start=1):
        ws_exec.column_dimensions[get_column_letter(col_idx)].width = width

    # Sheet 2: Mensual_vs_Presupuesto
    ws_m = wb.create_sheet("Mensual_vs_Presupuesto")
    m_headers = ["Mes", "Real EUR", "Presupuesto EUR", "Var. EUR", "Var. %", "Beneficio EUR", "Margen %", "Acumulado EUR"]
    for idx, h in enumerate(m_headers, start=1):
        c = ws_m.cell(1, idx, h)
        c.font = hdr_font
        c.fill = dark_fill
    months_list = sorted(df_v["mes"].unique())
    for i, ym in enumerate(months_list, start=2):
        ws_m.cell(i, 1, ym)
        ws_m.cell(i, 2, f"=SUMIFS(Fact_Ventas!$L$2:$L${n_v},Fact_Ventas!$D$2:$D${n_v},A{i})").number_format = "#,##0 €"
        ws_m.cell(i, 3, f"=SUMIFS(Dim_Presupuesto!$D$2:$D${n_b},Dim_Presupuesto!$A$2:$A${n_b},A{i})").number_format = "#,##0 €"
        ws_m.cell(i, 4, f"=B{i}-C{i}").number_format = "#,##0 €"
        ws_m.cell(i, 5, f"=IFERROR(D{i}/C{i},0)").number_format = "+0.0%;-0.0%;0.0%"
        ws_m.cell(i, 6, f"=SUMIFS(Fact_Ventas!$N$2:$N${n_v},Fact_Ventas!$D$2:$D${n_v},A{i})").number_format = "#,##0 €"
        ws_m.cell(i, 7, f"=IFERROR(F{i}/B{i},0)").number_format = "0.0%"
        ws_m.cell(i, 8, f"=SUM($B$2:B{i})").number_format = "#,##0 €"
    ws_m.freeze_panes = "A2"
    for col_idx, width in enumerate([11, 15, 16, 14, 11, 15, 11, 16], start=1):
        ws_m.column_dimensions[get_column_letter(col_idx)].width = width

    # Native openpyxl charts embedded on Resumen_Ejecutivo
    bar = BarChart()
    bar.title = "Ingresos vs Presupuesto por Región"
    bar.y_axis.title = "EUR"
    data_ref = Reference(ws_exec, min_col=3, max_col=3, min_row=9, max_row=9 + len(regions))
    bud_ref = Reference(ws_exec, min_col=6, max_col=6, min_row=9, max_row=9 + len(regions))
    cats_ref = Reference(ws_exec, min_col=1, min_row=10, max_row=9 + len(regions))
    bar.add_data(data_ref, titles_from_data=True)
    bar.add_data(bud_ref, titles_from_data=True)
    bar.set_categories(cats_ref)
    bar.width = 16
    bar.height = 8.5
    ws_exec.add_chart(bar, "I4")

    line = LineChart()
    line.title = "Evolución Mensual: Real vs Presupuesto"
    line.y_axis.title = "EUR"
    l_data = Reference(ws_m, min_col=2, max_col=3, min_row=1, max_row=1 + len(months_list))
    l_cats = Reference(ws_m, min_col=1, min_row=2, max_row=1 + len(months_list))
    line.add_data(l_data, titles_from_data=True)
    line.set_categories(l_cats)
    line.width = 16
    line.height = 8.5
    ws_exec.add_chart(line, "I19")

    # Sheet 3: Pareto_Productos
    ws_p = wb.create_sheet("Pareto_Productos")
    p_headers = ["SKU", "Producto", "Categoría", "Ingresos EUR", "Beneficio EUR", "Peso %", "Acumulado %", "Clase ABC"]
    for idx, h in enumerate(p_headers, start=1):
        c = ws_p.cell(1, idx, h)
        c.font = hdr_font
        c.fill = dark_fill
    sku_prof = (
        df_v.groupby(["sku", "categoria"])["beneficio_bruto_eur"].sum().reset_index()
        .merge(df_p[["sku", "producto"]], on="sku", how="left")
        .sort_values("beneficio_bruto_eur", ascending=False)
        .reset_index(drop=True)
    )
    last_p = len(sku_prof) + 1
    for i, r in enumerate(sku_prof.itertuples(index=False), start=2):
        ws_p.cell(i, 1, r.sku)
        ws_p.cell(i, 2, r.producto)
        ws_p.cell(i, 3, r.categoria)
        ws_p.cell(i, 4, f"=SUMIFS(Fact_Ventas!$L$2:$L${n_v},Fact_Ventas!$G$2:$G${n_v},A{i})").number_format = "#,##0 €"
        ws_p.cell(i, 5, f"=SUMIFS(Fact_Ventas!$N$2:$N${n_v},Fact_Ventas!$G$2:$G${n_v},A{i})").number_format = "#,##0 €"
        ws_p.cell(i, 6, f"=IFERROR(E{i}/SUM($E$2:$E${last_p}),0)").number_format = "0.0%"
        ws_p.cell(i, 7, f"=SUM($F$2:F{i})").number_format = "0.0%"
        ws_p.cell(i, 8, f'=IF(G{i}<=0.8,"A",IF(G{i}<=0.95,"B","C"))')
    ws_p.freeze_panes = "A2"
    for col_idx, width in enumerate([11, 20, 14, 15, 15, 10, 13, 11], start=1):
        ws_p.column_dimensions[get_column_letter(col_idx)].width = width

    # Sheet 4: Calidad_Datos (formula-driven assertions)
    ws_dq = wb.create_sheet("Calidad_Datos")
    dq_headers = ["Control", "Regla", "Valor", "Estado"]
    for idx, h in enumerate(dq_headers, start=1):
        c = ws_dq.cell(1, idx, h)
        c.font = hdr_font
        c.fill = dark_fill
    dq_rows = [
        ("order_id_blanks", "Sin order_id vacíos en Fact_Ventas", f"=COUNTBLANK(Fact_Ventas!A2:A{n_v})"),
        ("negative_revenue", "Sin ingresos negativos en Fact_Ventas", f'=COUNTIF(Fact_Ventas!L2:L{n_v},"<0")'),
        ("zero_units", "Sin líneas con unidades <= 0", f'=COUNTIF(Fact_Ventas!I2:I{n_v},"<=0")'),
        ("budget_blanks", "Sin importes vacíos en Dim_Presupuesto", f"=COUNTBLANK(Dim_Presupuesto!D2:D{n_b})"),
        ("budget_negative", "Sin presupuestos <= 0", f'=COUNTIF(Dim_Presupuesto!D2:D{n_b},"<=0")'),
    ]
    for i, (cid, rule, formula) in enumerate(dq_rows, start=2):
        ws_dq.cell(i, 1, cid)
        ws_dq.cell(i, 2, rule)
        ws_dq.cell(i, 3, formula).number_format = "0"
        st = ws_dq.cell(i, 4, f'=IF(C{i}=0,"PASS","FAIL")')
        st.fill = pass_fill
        st.font = Font(name="Calibri", size=10, bold=True, color="15803D")
    ws_dq.freeze_panes = "A2"
    for col_idx, width in enumerate([20, 40, 12, 12], start=1):
        ws_dq.column_dimensions[get_column_letter(col_idx)].width = width

    # Sheet 5: Fact_Ventas
    ws_f = wb.create_sheet("Fact_Ventas")
    ws_f.append(list(df_v.columns))
    for cell in ws_f[1]:
        cell.font = hdr_font
        cell.fill = dark_fill
    for row in df_v.itertuples(index=False, name=None):
        ws_f.append(list(row))
    ws_f.auto_filter.ref = f"A1:{get_column_letter(len(df_v.columns))}{n_v}"
    ws_f.freeze_panes = "A2"

    # Sheet 6: Dim_Presupuesto
    ws_b = wb.create_sheet("Dim_Presupuesto")
    ws_b.append(list(df_b.columns))
    for cell in ws_b[1]:
        cell.font = hdr_font
        cell.fill = dark_fill
    for row in df_b.itertuples(index=False, name=None):
        ws_b.append(list(row))
    ws_b.auto_filter.ref = f"A1:{get_column_letter(len(df_b.columns))}{n_b}"
    ws_b.freeze_panes = "A2"

    _ = sub_fill
    wb.save(out_xlsx)


def _pdf_escape(text: str) -> bytes:
    """Encode Spanish/Latin-1 text safely as PDF WinAnsi literal string."""
    raw = text.encode("cp1252", errors="replace")
    out = bytearray()
    for b in raw:
        if b in (ord("\\"), ord("("), ord(")")):
            out.append(ord("\\"))
            out.append(b)
        elif 32 <= b <= 126:
            out.append(b)
        else:
            out.extend(f"\\{b:03o}".encode("ascii"))
    return bytes(out)


def _build_executive_pdf(metrics: dict, out_pdf: Path) -> None:
    """Create a crisp 1-page selectable-text Executive Summary PDF (PDF 1.4, pure Python)."""
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    s = metrics["summary"]
    regs = metrics["regions"]

    cmds: list[bytes] = []

    def rect(x: float, y: float, w: float, h: float, fill: str, stroke: str | None = None) -> None:
        cmds.append(f"{fill} rg {x:.1f} {y:.1f} {w:.1f} {h:.1f} re f".encode("ascii"))
        if stroke:
            cmds.append(f"{stroke} RG 0.8 w {x:.1f} {y:.1f} {w:.1f} {h:.1f} re S".encode("ascii"))

    def text_at(x: float, y: float, size: float, txt: str, bold: bool = False, color: str = "0.06 0.09 0.16") -> None:
        font = "F2" if bold else "F1"
        esc = _pdf_escape(txt)
        cmds.append(f"BT {color} rg /{font} {size:.1f} Tf 1 0 0 1 {x:.1f} {y:.1f} Tm (".encode("ascii") + esc + b") Tj ET")

    # Header band (A4 portrait 595 x 842 pt)
    rect(0, 742, 595, 100, "0.06 0.09 0.16")
    text_at(42, 798, 20, "Retail Iberia — Resumen Ejecutivo P&L y BI", bold=True, color="1 1 1")
    text_at(42, 774, 10.5, "Pack Excel + Power BI (DAX / Power Query / Star Schema) · Periodo 2024–2025", color="0.80 0.84 0.88")
    text_at(42, 756, 9, "Autor: Manuel Verdejo García · Matemático y Analista de Datos", color="0.58 0.64 0.72")

    # KPI Cards
    kpis = [
        ("INGRESOS NETOS", f"EUR {s['total_revenue_eur']:,.0f}"),
        ("BENEFICIO BRUTO", f"EUR {s['total_gross_profit_eur']:,.0f}"),
        ("MARGEN BRUTO", f"{s['gross_margin_pct']:.1f}%"),
        ("VS PRESUPUESTO", f"{s['budget_variance_pct']:+.1f}%"),
    ]
    cw, gap = 119.0, 11.5
    for idx, (lbl, val) in enumerate(kpis):
        x = 42 + idx * (cw + gap)
        rect(x, 658, cw, 60, "0.97 0.98 0.99", "0.89 0.91 0.94")
        text_at(x + 12, 699, 7.5, lbl, bold=True, color="0.39 0.45 0.55")
        text_at(x + 12, 675, 13.5, val, bold=True)

    # Regional horizontal bar chart
    text_at(42, 622, 13, "Desempeño por Región — Ingresos Netos vs. Presupuesto (EUR)", bold=True)
    max_r = max((max(r["revenue_eur"], r["budget_eur"]) for r in regs), default=1.0) * 1.12
    y_top = 592
    for idx, r in enumerate(regs):
        yy = y_top - idx * 36
        text_at(42, yy + 7, 10, r["region"], bold=True)
        w_rev = (r["revenue_eur"] / max_r) * 290
        w_bud = (r["budget_eur"] / max_r) * 290
        rect(128, yy + 10, w_rev, 9, "0.12 0.23 0.37")
        rect(128, yy, w_bud, 7, "0.58 0.64 0.72")
        info = f"EUR {r['revenue_eur']/1000:,.0f}k  ({r['var_pct']:+.1f}% vs ppt · Mg {r['margin_pct']:.1f}%)"
        text_at(428, yy + 5, 8.8, info, color="0.20 0.25 0.33")

    rect(42, 412, 511, 1, "0.89 0.91 0.94")
    # Key findings & actions
    text_at(42, 384, 13, "Conclusiones Clave y Plan de Acción", bold=True)
    findings = [
        f"1. Rentabilidad por mix: {s['top_margin_category']} aporta el mayor margen bruto ({s['top_margin_pct']:.1f}%),",
        "   mientras que Electrónica genera volumen pero presiona el margen medio.",
        f"2. Foco regional: {s['best_region']} lidera el cumplimiento sobre presupuesto;",
        f"   {s['worst_region']} requiere revisión comercial y promocional para cerrar su desviación.",
        f"3. Concentración Pareto: los {s['class_a_skus']} SKUs clase A explican ~80% del beneficio bruto.",
        "   Priorizar stock de seguridad y acuerdos con proveedor en esas referencias.",
        f"4. Gobierno y calidad: {s['orders_count']:,} pedidos validados con 5 controles automáticos",
        "   en Excel (0 nulos, 0 negativos) y modelo en estrella listo para Power BI con RLS.",
    ]
    for i, line in enumerate(findings):
        text_at(42, 354 - i * 19, 10, line, color="0.20 0.25 0.33")

    # Deliverables footer box
    rect(42, 108, 511, 74, "0.97 0.98 0.99", "0.89 0.91 0.94")
    text_at(58, 160, 10.5, "Entregables del Pack (todos reproducibles):", bold=True)
    text_at(58, 141, 9.2, "- output/Retail_Executive_KPI_Pack.xlsx  (6 pestañas con fórmulas SUMIFS, IFERROR y 2 gráficos)", color="0.28 0.33 0.41")
    text_at(58, 125, 9.2, "- powerbi/measures.dax, transform.pq, star_schema.md  (18 medidas DAX, Power Query M y RLS)", color="0.28 0.33 0.41")

    text_at(42, 46, 8, "manuelverdejo.github.io  ·  Generado automáticamente por build_retail_bi_pack.py", color="0.45 0.50 0.58")

    stream = b"\n".join(cmds)
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >> endobj\n",
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >> endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >> endobj\n",
        f"6 0 obj << /Length {len(stream)} >> stream\n".encode("ascii") + stream + b"\nendstream endobj\n",
    ]
    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(pdf))
        pdf.extend(obj)
    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    pdf.extend(f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    out_pdf.write_bytes(bytes(pdf))


def _render_revenue_budget_svg(monthly: list[dict], out_path: Path) -> None:
    w, h = 820, 340
    pad_l, pad_r, pad_t, pad_b = 70, 32, 50, 56
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    max_val = max((max(r["revenue_eur"], r["budget_eur"]) for r in monthly), default=1.0) * 1.15
    n = len(monthly)
    bw = max(7.0, plot_w / max(n, 1) * 0.58)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="Ingresos reales frente a presupuesto mensual">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="70" y="28" fill="#0f172a" font-family="Inter,-apple-system,sans-serif" font-size="14" font-weight="700">Retail Iberia — Ingresos Reales vs. Presupuesto Mensual (EUR)</text>',
    ]
    for i in range(5):
        y = pad_t + plot_h * (1 - i / 4)
        val = max_val * i / 4
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#eef2f6" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#64748b" font-family="monospace" font-size="10">{val/1000:.0f}k</text>')

    b_pts = []
    for idx, r in enumerate(monthly):
        cx = pad_l + (idx + 0.5) * (plot_w / max(n, 1))
        bh = (r["revenue_eur"] / max_val) * plot_h
        col = "#1e3a5f" if r["revenue_eur"] >= r["budget_eur"] else "#64748b"
        parts.append(f'<rect x="{cx - bw/2:.1f}" y="{pad_t + plot_h - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{col}" fill-opacity="0.82"/>')
        by = pad_t + plot_h - (r["budget_eur"] / max_val) * plot_h
        b_pts.append(f"{cx:.1f},{by:.1f}")
        if idx % 3 == 0 or idx == n - 1:
            parts.append(f'<text x="{cx:.1f}" y="{h - 24}" text-anchor="middle" fill="#64748b" font-family="monospace" font-size="10">{html.escape(r["mes"][2:])}</text>')

    parts.append(f'<polyline fill="none" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="4,3" points="{" ".join(b_pts)}"/>')
    parts.append('<rect x="540" y="17" width="11" height="11" rx="2" fill="#1e3a5f"/><text x="556" y="26" fill="#334155" font-family="Inter,sans-serif" font-size="10.5">Real (&gt;= Ppt)</text>')
    parts.append('<line x1="646" y1="22" x2="668" y2="22" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="4,3"/><text x="674" y="26" fill="#334155" font-family="Inter,sans-serif" font-size="10.5">Presupuesto</text>')
    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def _render_region_mix_svg(regs: list[dict], out_path: Path) -> None:
    w, h = 820, 310
    pad_l, pad_r, pad_t, pad_b = 110, 125, 50, 34
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    max_v = max((max(r["revenue_eur"], r["budget_eur"]) for r in regs), default=1.0) * 1.15
    slot = plot_h / max(len(regs), 1)
    bh = min(17.0, slot * 0.34)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="Ingresos y presupuesto por región">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="28" y="28" fill="#0f172a" font-family="Inter,-apple-system,sans-serif" font-size="14" font-weight="700">Ingresos Reales vs. Presupuesto y Margen por Región</text>',
    ]
    for idx, r in enumerate(regs):
        cy = pad_t + idx * slot + (slot - bh * 2 - 4) / 2
        wr = (r["revenue_eur"] / max_v) * plot_w
        wb = (r["budget_eur"] / max_v) * plot_w
        parts.append(f'<text x="{pad_l - 12}" y="{cy + bh + 4:.1f}" text-anchor="end" fill="#0f172a" font-family="Inter,sans-serif" font-size="12" font-weight="600">{html.escape(r["region"])}</text>')
        parts.append(f'<rect x="{pad_l}" y="{cy:.1f}" width="{wr:.1f}" height="{bh:.1f}" rx="2" fill="#0f172a"/>')
        parts.append(f'<rect x="{pad_l}" y="{cy + bh + 4:.1f}" width="{wb:.1f}" height="{bh:.1f}" rx="2" fill="#94a3b8"/>')
        parts.append(f'<text x="{pad_l + max(wr, wb) + 8:.1f}" y="{cy + bh + 4:.1f}" fill="#334155" font-family="monospace" font-size="10">{r["var_pct"]:+.1f}% · Mg {r["margin_pct"]:.1f}%</text>')
    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def _render_pareto_svg(pareto: list[dict], out_path: Path) -> None:
    w, h = 820, 310
    pad_l, pad_r, pad_t, pad_b = 68, 56, 50, 52
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    n = len(pareto)
    max_gp = max((r["gross_profit_eur"] for r in pareto), default=1.0) * 1.15
    bw = max(8.0, plot_w / max(n, 1) * 0.64)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="Curva de Pareto ABC de beneficio bruto por SKU">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="68" y="28" fill="#0f172a" font-family="Inter,-apple-system,sans-serif" font-size="14" font-weight="700">Análisis Pareto ABC — Beneficio Bruto Acumulado por SKU</text>',
    ]
    pts = []
    for idx, r in enumerate(pareto):
        cx = pad_l + (idx + 0.5) * (plot_w / max(n, 1))
        bh = (r["gross_profit_eur"] / max_gp) * plot_h
        col = "#0f172a" if r["abc"] == "A" else ("#475569" if r["abc"] == "B" else "#cbd5e1")
        parts.append(f'<rect x="{cx - bw/2:.1f}" y="{pad_t + plot_h - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
        cy = pad_t + plot_h - (r["cum_pct"] / 100.0) * plot_h
        pts.append(f"{cx:.1f},{cy:.1f}")
        if idx % 2 == 0 or idx == n - 1:
            parts.append(f'<text x="{cx:.1f}" y="{h - 22}" text-anchor="middle" fill="#64748b" font-family="monospace" font-size="9">{html.escape(r["sku"].replace("SKU-", ""))}</text>')

    y80 = pad_t + plot_h * 0.2
    parts.append(f'<line x1="{pad_l}" y1="{y80:.1f}" x2="{w - pad_r}" y2="{y80:.1f}" stroke="#dc2626" stroke-width="1.4" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{w - pad_r + 6}" y="{y80 + 4:.1f}" fill="#dc2626" font-family="monospace" font-size="10">80%</text>')
    parts.append(f'<polyline fill="none" stroke="#0f766e" stroke-width="2.2" points="{" ".join(pts)}"/>')
    parts.append(f'<text x="{w - pad_r + 6}" y="{pad_t + 4:.1f}" fill="#0f766e" font-family="monospace" font-size="10">100%</text>')
    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def _build_demo_html(metrics: dict, out_path: Path) -> None:
    dax_txt = (POWERBI_DIR / "measures.dax").read_text(encoding="utf-8")
    pq_txt = (POWERBI_DIR / "transform.pq").read_text(encoding="utf-8")
    payload = json.dumps({
        "regionYear": metrics["region_year"],
        "dax": dax_txt,
        "pq": pq_txt,
    }, ensure_ascii=False).replace("</", "<\\/")
    s = metrics["summary"]

    html_doc = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Pack Ejecutivo Excel + Power BI — Retail Iberia</title>
<style>
  :root {{ --bg:#f8fafc; --surface:#fff; --border:#e2e8f0; --text:#0f172a; --muted:#475569; --soft:#64748b; }}
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  body {{ font-family:Inter,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.55; padding:2rem 1rem 3rem; }}
  .wrap {{ max-width:1080px; margin:0 auto; }}
  .topbar {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:1rem; padding-bottom:1.25rem; border-bottom:1px solid var(--border); margin-bottom:1.75rem; }}
  h1 {{ font-size:1.55rem; letter-spacing:-0.02em; }}
  .sub {{ color:var(--muted); font-size:0.92rem; margin-top:0.25rem; }}
  .actions {{ display:flex; flex-wrap:wrap; gap:0.45rem; }}
  .btn {{ display:inline-block; padding:0.48rem 0.9rem; border:1px solid var(--border); background:var(--surface); color:var(--text); border-radius:4px; text-decoration:none; font-size:0.83rem; font-weight:600; cursor:pointer; }}
  .btn-dark {{ background:#0f172a; color:#fff; border-color:#0f172a; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:0.9rem; margin-bottom:1.5rem; }}
  .kpi {{ background:var(--surface); border:1px solid var(--border); border-radius:4px; padding:1rem 1.1rem; }}
  .kpi-label {{ font-size:0.75rem; text-transform:uppercase; letter-spacing:0.04em; color:var(--soft); font-weight:600; }}
  .kpi-val {{ font-size:1.42rem; font-weight:700; margin-top:0.2rem; }}
  .kpi-note {{ font-size:0.78rem; color:var(--muted); margin-top:0.15rem; }}
  .card {{ background:var(--surface); border:1px solid var(--border); border-radius:4px; padding:1.25rem; margin-bottom:1.25rem; }}
  .card h2 {{ font-size:1.05rem; margin-bottom:0.75rem; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:1.25rem; }}
  img.fig {{ width:100%; height:auto; display:block; border:1px solid #eef2f6; border-radius:4px; background:#fff; }}
  .tabs {{ display:flex; flex-wrap:wrap; gap:0.4rem; margin-bottom:0.75rem; }}
  .tab {{ appearance:none; border:1px solid var(--border); background:#fff; color:var(--muted); padding:0.35rem 0.72rem; border-radius:4px; cursor:pointer; font-size:0.8rem; font-weight:600; }}
  .tab.active {{ background:#0f172a; color:#fff; border-color:#0f172a; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.84rem; }}
  th, td {{ padding:0.55rem 0.65rem; border-bottom:1px solid #eef2f6; text-align:left; }}
  th {{ color:var(--soft); font-weight:600; font-size:0.78rem; background:#f8fafc; }}
  td.num, th.num {{ text-align:right; font-family:ui-monospace,Consolas,monospace; }}
  pre {{ background:#0f172a; color:#e2e8f0; padding:1rem; border-radius:4px; overflow-x:auto; font-size:0.79rem; line-height:1.5; max-height:360px; }}
  @media (max-width:820px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div>
      <h1>Pack Ejecutivo Excel + Power BI — Retail Iberia</h1>
      <p class="sub">Libro <code>.xlsx</code> con fórmulas vivas, Power Query M, 18 medidas DAX, modelo en estrella y resumen ejecutivo en PDF.</p>
    </div>
    <div class="actions">
      <a class="btn btn-dark" href="output/Retail_Executive_KPI_Pack.xlsx" download>Descargar .xlsx</a>
      <a class="btn" href="reports/Resumen_Ejecutivo_Retail_BI.pdf" target="_blank" rel="noopener noreferrer">PDF Ejecutivo</a>
      <a class="btn" href="../../index.html#proyectos">&larr; Portafolio</a>
    </div>
  </div>

  <div class="kpis" id="kpi-strip">
    <div class="kpi"><div class="kpi-label">Ingresos Netos</div><div class="kpi-val" id="k-rev">&euro;{s["total_revenue_eur"]:,.0f}</div><div class="kpi-note" id="k-ord">{s["orders_count"]:,} pedidos</div></div>
    <div class="kpi"><div class="kpi-label">Beneficio Bruto</div><div class="kpi-val" id="k-gp">&euro;{s["total_gross_profit_eur"]:,.0f}</div><div class="kpi-note">2024–2025</div></div>
    <div class="kpi"><div class="kpi-label">Margen Bruto %</div><div class="kpi-val" id="k-mg">{s["gross_margin_pct"]:.1f}%</div><div class="kpi-note">Mejor cat.: {html.escape(s["top_margin_category"])}</div></div>
    <div class="kpi"><div class="kpi-label">Var. vs Presupuesto</div><div class="kpi-val" id="k-var">{s["budget_variance_pct"]:+.1f}%</div><div class="kpi-note">SKUs clase A: {s["class_a_skus"]}</div></div>
  </div>

  <div class="card">
    <h2>Filtro interactivo por año y región</h2>
    <div class="tabs" id="year-tabs">
      <button type="button" class="tab active" data-year="ALL">Todos (2024–2025)</button>
      <button type="button" class="tab" data-year="2024">2024</button>
      <button type="button" class="tab" data-year="2025">2025</button>
    </div>
    <table>
      <thead><tr><th>Región</th><th class="num">Pedidos</th><th class="num">Real EUR</th><th class="num">Presupuesto EUR</th><th class="num">Var. %</th><th class="num">Beneficio EUR</th><th class="num">Margen %</th></tr></thead>
      <tbody id="reg-tbody"></tbody>
    </table>
  </div>

  <div class="card">
    <h2>Visualizaciones ejecutivas</h2>
    <img class="fig" src="figures/revenue_vs_budget.svg" alt="Ingresos vs presupuesto mensual">
    <div class="grid2" style="margin-top:1rem;">
      <img class="fig" src="figures/region_margin_mix.svg" alt="Mix regional y margen">
      <img class="fig" src="figures/pareto_abc_profit.svg" alt="Curva Pareto ABC">
    </div>
  </div>

  <div class="card">
    <h2>Código Power BI (DAX &amp; Power Query M)</h2>
    <div class="tabs">
      <button type="button" class="tab active" id="tab-dax">measures.dax (18 medidas)</button>
      <button type="button" class="tab" id="tab-pq">transform.pq (Power Query M)</button>
    </div>
    <pre><code id="bi-code"></code></pre>
  </div>
</div>
<script>
(function () {{
  var DATA = {payload};
  var activeYear = 'ALL';
  var tbody = document.getElementById('reg-tbody');

  function fmtEur(v) {{ return '€' + Math.round(v).toLocaleString('es-ES'); }}
  function render() {{
    var filtered = activeYear === 'ALL' ? DATA.regionYear : DATA.regionYear.filter(function (r) {{ return String(r.anio) === activeYear; }});
    var agg = {{}};
    filtered.forEach(function (r) {{
      if (!agg[r.region]) agg[r.region] = {{region:r.region, orders:0, rev:0, bud:0, gp:0}};
      agg[r.region].orders += r.orders_count;
      agg[r.region].rev += r.revenue_eur;
      agg[r.region].bud += r.budget_eur;
      agg[r.region].gp += r.gross_profit_eur;
    }});
    var list = Object.keys(agg).map(function (k) {{ return agg[k]; }}).sort(function (a, b) {{ return b.rev - a.rev; }});
    var tRev = 0, tBud = 0, tGp = 0, tOrd = 0;
    tbody.innerHTML = list.map(function (r) {{
      tRev += r.rev; tBud += r.bud; tGp += r.gp; tOrd += r.orders;
      var vpct = r.bud ? ((r.rev - r.bud) / r.bud * 100) : 0;
      var mg = r.rev ? (r.gp / r.rev * 100) : 0;
      return '<tr><td><strong>' + r.region + '</strong></td>' +
        '<td class="num">' + r.orders.toLocaleString('es-ES') + '</td>' +
        '<td class="num">' + fmtEur(r.rev) + '</td>' +
        '<td class="num">' + fmtEur(r.bud) + '</td>' +
        '<td class="num">' + (vpct >= 0 ? '+' : '') + vpct.toFixed(1) + '%</td>' +
        '<td class="num">' + fmtEur(r.gp) + '</td>' +
        '<td class="num">' + mg.toFixed(1) + '%</td></tr>';
    }}).join('');
    document.getElementById('k-rev').textContent = fmtEur(tRev);
    document.getElementById('k-ord').textContent = tOrd.toLocaleString('es-ES') + ' pedidos';
    document.getElementById('k-gp').textContent = fmtEur(tGp);
    document.getElementById('k-mg').textContent = (tRev ? (tGp / tRev * 100) : 0).toFixed(1) + '%';
    var tv = tBud ? ((tRev - tBud) / tBud * 100) : 0;
    document.getElementById('k-var').textContent = (tv >= 0 ? '+' : '') + tv.toFixed(1) + '%';
  }}

  var yTabs = document.getElementById('year-tabs');
  yTabs.addEventListener('click', function (e) {{
    var b = e.target.closest('[data-year]');
    if (!b) return;
    activeYear = b.getAttribute('data-year');
    Array.prototype.forEach.call(yTabs.children, function (c) {{ c.classList.remove('active'); }});
    b.classList.add('active');
    render();
  }});
  render();

  var biCode = document.getElementById('bi-code');
  var tabDax = document.getElementById('tab-dax');
  var tabPq = document.getElementById('tab-pq');
  biCode.textContent = DATA.dax;
  tabDax.addEventListener('click', function () {{ tabDax.classList.add('active'); tabPq.classList.remove('active'); biCode.textContent = DATA.dax; }});
  tabPq.addEventListener('click', function () {{ tabPq.classList.add('active'); tabDax.classList.remove('active'); biCode.textContent = DATA.pq; }});
}})();
</script>
</body>
</html>
"""
    out_path.write_text(html_doc, encoding="utf-8")


def build_pack(
    data_dir: Path = DATA_DIR,
    output_dir: Path = OUTPUT_DIR,
    figures_dir: Path = FIGURES_DIR,
    reports_dir: Path = REPORTS_DIR,
    demo_path: Path | None = None,
    seed: int = 42,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    if demo_path is None:
        demo_path = BASE_DIR / "demo.html"

    data = generate_retail_data(data_dir=data_dir, seed=seed)
    df_v, df_b = data["ventas"], data["presupuesto"]

    total_rev = float(df_v["ingreso_neto_eur"].sum())
    total_gp = float(df_v["beneficio_bruto_eur"].sum())
    total_bud = float(df_b["presupuesto_eur"].sum())
    var_pct = (total_rev - total_bud) / total_bud * 100.0 if total_bud else 0.0

    # Monthly
    m_v = df_v.groupby("mes").agg(revenue_eur=("ingreso_neto_eur", "sum"), gross_profit_eur=("beneficio_bruto_eur", "sum")).reset_index()
    m_b = df_b.groupby("mes").agg(budget_eur=("presupuesto_eur", "sum")).reset_index()
    monthly = m_v.merge(m_b, on="mes", how="left").sort_values("mes").to_dict("records")

    # Regional
    r_v = df_v.groupby("region").agg(orders_count=("order_id", "count"), revenue_eur=("ingreso_neto_eur", "sum"), gross_profit_eur=("beneficio_bruto_eur", "sum")).reset_index()
    r_b = df_b.groupby("region").agg(budget_eur=("presupuesto_eur", "sum")).reset_index()
    reg_df = r_v.merge(r_b, on="region", how="left")
    reg_df["var_pct"] = (reg_df["revenue_eur"] - reg_df["budget_eur"]) / reg_df["budget_eur"] * 100.0
    reg_df["margin_pct"] = reg_df["gross_profit_eur"] / reg_df["revenue_eur"] * 100.0
    reg_df = reg_df.sort_values("revenue_eur", ascending=False)
    regs = reg_df.to_dict("records")

    # Region + Year for interactive filter
    ry_v = df_v.groupby(["anio", "region"]).agg(orders_count=("order_id", "count"), revenue_eur=("ingreso_neto_eur", "sum"), gross_profit_eur=("beneficio_bruto_eur", "sum")).reset_index()
    ry_b = df_b.groupby(["anio", "region"]).agg(budget_eur=("presupuesto_eur", "sum")).reset_index()
    region_year = ry_v.merge(ry_b, on=["anio", "region"], how="left").to_dict("records")

    # Category margin
    cat_df = df_v.groupby("categoria").agg(revenue_eur=("ingreso_neto_eur", "sum"), gross_profit_eur=("beneficio_bruto_eur", "sum")).reset_index()
    cat_df["margin_pct"] = cat_df["gross_profit_eur"] / cat_df["revenue_eur"] * 100.0
    top_cat = cat_df.sort_values("margin_pct", ascending=False).iloc[0]

    # Pareto ABC
    par_df = df_v.groupby("sku").agg(gross_profit_eur=("beneficio_bruto_eur", "sum")).reset_index().sort_values("gross_profit_eur", ascending=False).reset_index(drop=True)
    par_df["share_pct"] = par_df["gross_profit_eur"] / par_df["gross_profit_eur"].sum() * 100.0
    par_df["cum_pct"] = par_df["share_pct"].cumsum()
    par_df["abc"] = np.where(par_df["cum_pct"] <= 80.0, "A", np.where(par_df["cum_pct"] <= 95.0, "B", "C"))
    class_a = int((par_df["abc"] == "A").sum())

    metrics = {
        "summary": {
            "orders_count": int(len(df_v)),
            "total_revenue_eur": round(total_rev, 2),
            "total_gross_profit_eur": round(total_gp, 2),
            "total_budget_eur": round(total_bud, 2),
            "gross_margin_pct": round(total_gp / total_rev * 100.0, 2),
            "budget_variance_pct": round(var_pct, 2),
            "top_margin_category": str(top_cat["categoria"]),
            "top_margin_pct": round(float(top_cat["margin_pct"]), 1),
            "best_region": str(reg_df.sort_values("var_pct", ascending=False).iloc[0]["region"]),
            "worst_region": str(reg_df.sort_values("var_pct", ascending=True).iloc[0]["region"]),
            "class_a_skus": max(class_a, 1),
        },
        "regions": regs,
        "region_year": region_year,
        "monthly": monthly,
        "pareto": par_df.to_dict("records"),
    }

    (output_dir / "bi_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    _build_excel_workbook(data, output_dir / "Retail_Executive_KPI_Pack.xlsx")
    _build_executive_pdf(metrics, reports_dir / "Resumen_Ejecutivo_Retail_BI.pdf")
    _render_revenue_budget_svg(monthly, figures_dir / "revenue_vs_budget.svg")
    _render_region_mix_svg(regs, figures_dir / "region_margin_mix.svg")
    _render_pareto_svg(metrics["pareto"], figures_dir / "pareto_abc_profit.svg")
    _build_demo_html(metrics, demo_path)
    return metrics


def main() -> None:
    m = build_pack()
    print(json.dumps(m["summary"], indent=2))


if __name__ == "__main__":
    main()
