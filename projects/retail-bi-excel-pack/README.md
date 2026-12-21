# Retail Iberia — Executive Excel + Power BI Business Pack

Business Intelligence & Financial P&L pack combining a **formula-driven Excel workbook (`.xlsx`) with conditional formatting & native charts**, a **Power BI semantic model kit** (DAX, Power Query M & Star Schema with RLS), a **1-page Executive Summary PDF**, and an interactive HTML preview with cross-filters and Light/Dark theme.

- **Interactive Demo & Code Viewer (Copy DAX / M):** [`demo.html`](demo.html)
- **Download Excel Pack:** [`output/Retail_Executive_KPI_Pack.xlsx`](output/Retail_Executive_KPI_Pack.xlsx)
- **Executive Summary PDF:** [`reports/Resumen_Ejecutivo_Retail_BI.pdf`](reports/Resumen_Ejecutivo_Retail_BI.pdf)
- **Automated Tests:** [`tests/test_retail_bi_pack.py`](tests/test_retail_bi_pack.py)

## Contents
- **Excel (`output/Retail_Executive_KPI_Pack.xlsx`)**: 6 sheets (`Resumen_Ejecutivo`, `Mensual_vs_Presupuesto`, `Pareto_Productos`, `Calidad_Datos`, `Fact_Ventas`, `Dim_Presupuesto`) powered by live `SUM`, `SUMIFS`, `COUNTIFS`, `IFERROR`, `COUNTBLANK`, `COUNTIF`, ABC Pareto formulas, conditional formatting (`CellIsRule` green/red on variance % & `DataBarRule` on gross profit), and 2 native charts.
- **Power BI Kit (`powerbi/`)**: [`measures.dax`](powerbi/measures.dax) (18 KPI, budget variance, YoY/YTD, return rate, and Pareto measures), [`transform.pq`](powerbi/transform.pq) (Power Query M ETL script), and [`star_schema.md`](powerbi/star_schema.md) (star schema & RLS guide).

## Visual Results

| Revenue vs Budget | Regional Mix & Margin Spread |
| :---: | :---: |
| ![Revenue vs Budget](figures/revenue_vs_budget.svg) | ![Region Mix](figures/region_margin_mix.svg) |

![Pareto ABC Curve](figures/pareto_abc_profit.svg)

## Run Locally

```bash
pip install -r requirements.txt
python build_retail_bi_pack.py
pytest tests/ -v
```
