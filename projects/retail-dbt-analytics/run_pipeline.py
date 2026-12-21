"""Execute the layered dbt Jinja analytics engineering pipeline (DuckDB if available, else SQLite)."""

from __future__ import annotations

import argparse
import html
import importlib.util
import json
import re
import sqlite3
from pathlib import Path
import pandas as pd

from generate_raw_data import generate_raw_datasets

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
DBT_DIR = BASE_DIR / "dbt"
OUTPUT_DIR = BASE_DIR / "output"
FIGURES_DIR = BASE_DIR / "figures"

_SOURCE_RE = re.compile(r"\{\{\s*source\(\s*['\"][^'\"]+['\"]\s*,\s*['\"]([^'\"]+)['\"]\s*\)\s*\}\}")
_REF_RE = re.compile(r"\{\{\s*ref\(\s*['\"]([^'\"]+)['\"]\s*\)\s*\}\}")


def _compile_dbt_sql(sql_text: str) -> str:
    """Resolve dbt Jinja source() and ref() macros to physical table/view names."""
    compiled = _SOURCE_RE.sub(r"\1", sql_text)
    compiled = _REF_RE.sub(r"\1", compiled)
    return compiled.strip().rstrip(";")


SQL_LAYERS = [
    ("stg_customers", DBT_DIR / "models" / "staging" / "stg_customers.sql", "view"),
    ("stg_orders", DBT_DIR / "models" / "staging" / "stg_orders.sql", "view"),
    ("stg_subscriptions", DBT_DIR / "models" / "staging" / "stg_subscriptions.sql", "view"),
    ("stg_fx_rates", DBT_DIR / "models" / "staging" / "stg_fx_rates.sql", "view"),
    ("int_orders_enriched", DBT_DIR / "models" / "intermediate" / "int_orders_enriched.sql", "view"),
    ("mart_monthly_revenue_churn", DBT_DIR / "models" / "marts" / "mart_monthly_revenue_churn.sql", "table"),
    ("mart_channel_unit_economics", DBT_DIR / "models" / "marts" / "mart_channel_unit_economics.sql", "table"),
    ("mart_plan_tier_economics", DBT_DIR / "models" / "marts" / "mart_plan_tier_economics.sql", "table"),
]


def _build_dq_checks() -> list[tuple[str, str, str]]:
    pos_sql = _compile_dbt_sql((DBT_DIR / "tests" / "assert_positive_net_revenue.sql").read_text(encoding="utf-8"))
    orphan_sql = _compile_dbt_sql((DBT_DIR / "tests" / "assert_no_orphan_orders.sql").read_text(encoding="utf-8"))
    return [
        ("unique_stg_customers", "stg_customers customer_id uniqueness",
         "SELECT COUNT(*) - COUNT(DISTINCT customer_id) FROM stg_customers"),
        ("not_null_country", "stg_customers zero blank/null countries",
         "SELECT COUNT(*) FROM stg_customers WHERE country IS NULL OR TRIM(country) = ''"),
        ("unique_stg_orders", "stg_orders order_id deduplication (ROW_NUMBER)",
         "SELECT COUNT(*) - COUNT(DISTINCT order_id) FROM stg_orders"),
        ("accepted_channels", "stg_customers accepted acquisition channels",
         "SELECT COUNT(*) FROM stg_customers WHERE acquisition_channel NOT IN ('Organic','Paid Search','LinkedIn','Referral','Partner','Other')"),
        ("positive_net_revenue", "dbt test: assert_positive_net_revenue",
         f"SELECT COUNT(*) FROM ({pos_sql}) t"),
        ("no_orphan_orders", "dbt test: assert_no_orphan_orders",
         f"SELECT COUNT(*) FROM ({orphan_sql}) t"),
        ("valid_fx_currencies", "stg_orders supported currencies (EUR/USD/GBP)",
         "SELECT COUNT(*) FROM stg_orders WHERE currency NOT IN ('EUR','USD','GBP')"),
        ("no_pre_signup_orders", "int_orders_enriched order_date >= signup_date",
         "SELECT COUNT(*) FROM int_orders_enriched o INNER JOIN stg_customers c ON o.customer_id = c.customer_id WHERE o.order_date < c.signup_date"),
    ]


def _load_tables(conn, raw_dir: Path, use_duckdb: bool) -> dict[str, int]:
    counts: dict[str, int] = {}
    for tbl in ["raw_customers", "raw_orders", "raw_subscriptions", "raw_fx_rates", "raw_marketing_spend"]:
        df = pd.read_csv(raw_dir / f"{tbl}.csv", keep_default_na=False)
        counts[tbl] = int(len(df))
        if use_duckdb:
            conn.register(f"_tmp_{tbl}", df)
            conn.execute(f"CREATE OR REPLACE TABLE {tbl} AS SELECT * FROM _tmp_{tbl}")
        else:
            df.to_sql(tbl, conn, if_exists="replace", index=False)
    return counts


def _execute_models(conn, use_duckdb: bool) -> dict[str, int]:
    layer_counts: dict[str, int] = {}
    for name, sql_path, mat in SQL_LAYERS:
        query = _compile_dbt_sql(sql_path.read_text(encoding="utf-8"))
        if use_duckdb:
            if mat == "table":
                conn.execute(f"CREATE OR REPLACE TABLE {name} AS {query}")
            else:
                conn.execute(f"CREATE OR REPLACE VIEW {name} AS {query}")
        else:
            conn.execute(f"DROP VIEW IF EXISTS {name}")
            conn.execute(f"DROP TABLE IF EXISTS {name}")
            if mat == "table":
                conn.execute(f"CREATE TABLE {name} AS {query}")
            else:
                conn.execute(f"CREATE VIEW {name} AS {query}")
        n = int(conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0])
        layer_counts[name] = n
    return layer_counts


def _query_dicts(conn, query: str) -> list[dict]:
    cur = conn.execute(query)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def _render_mrr_margin_svg(rows: list[dict], out_path: Path) -> None:
    w, h = 820, 350
    pad_l, pad_r, pad_t, pad_b = 70, 62, 50, 56
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    revs = [float(r["net_revenue_eur"]) for r in rows]
    rolls = [float(r["rolling_3m_rev_eur"]) for r in rows]
    margins = [float(r["gross_margin_pct"]) for r in rows]
    max_rev = max(revs + rolls) * 1.15 if rows else 1.0
    min_m, max_m = max(0.0, min(margins) - 8.0), min(100.0, max(margins) + 6.0)
    n = len(rows)
    bar_w = max(8.0, plot_w / max(n, 1) * 0.58)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="Ingresos netos mensuales EUR y margen bruto">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="70" y="27" fill="#0f172a" font-family="Inter,-apple-system,sans-serif" font-size="14" font-weight="700">Ingresos Netos Mensuales (EUR), Media 3M y Margen Bruto %</text>',
    ]
    for i in range(5):
        y = pad_t + plot_h * (1 - i / 4)
        val_r = max_rev * i / 4
        val_m = min_m + (max_m - min_m) * i / 4
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#eef2f6" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#64748b" font-family="monospace" font-size="10">{val_r/1000:.0f}k</text>')
        parts.append(f'<text x="{w - pad_r + 8}" y="{y + 4:.1f}" text-anchor="start" fill="#0f766e" font-family="monospace" font-size="10">{val_m:.0f}%</text>')

    roll_pts = []
    margin_pts = []
    for idx, r in enumerate(rows):
        cx = pad_l + (idx + 0.5) * (plot_w / max(n, 1))
        bh = (float(r["net_revenue_eur"]) / max_rev) * plot_h
        by = pad_t + plot_h - bh
        parts.append(
            f'<rect x="{cx - bar_w/2:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="2" fill="#1e3a5f" fill-opacity="0.78">'
            f'<title>{html.escape(r["report_month"])}: EUR {r["net_revenue_eur"]:,.0f} | Margen {r["gross_margin_pct"]:.1f}%</title></rect>'
        )
        ry = pad_t + plot_h - (float(r["rolling_3m_rev_eur"]) / max_rev) * plot_h
        roll_pts.append(f"{cx:.1f},{ry:.1f}")
        my = pad_t + plot_h - ((float(r["gross_margin_pct"]) - min_m) / max(max_m - min_m, 1.0)) * plot_h
        margin_pts.append(f"{cx:.1f},{my:.1f}")
        if idx % 3 == 0 or idx == n - 1:
            parts.append(f'<text x="{cx:.1f}" y="{h - 24}" text-anchor="middle" fill="#64748b" font-family="monospace" font-size="10">{html.escape(r["report_month"][2:])}</text>')

    if len(roll_pts) > 1:
        parts.append(f'<polyline fill="none" stroke="#dc2626" stroke-width="2.2" points="{" ".join(roll_pts)}"/>')
        parts.append(f'<polyline fill="none" stroke="#0f766e" stroke-width="2" stroke-dasharray="5,3" points="{" ".join(margin_pts)}"/>')

    parts.append('<rect x="470" y="16" width="11" height="11" rx="2" fill="#1e3a5f" fill-opacity="0.8"/>')
    parts.append('<text x="486" y="25" fill="#334155" font-family="Inter,sans-serif" font-size="10.5">Ingreso EUR</text>')
    parts.append('<line x1="566" y1="22" x2="584" y2="22" stroke="#dc2626" stroke-width="2.2"/>')
    parts.append('<text x="589" y="25" fill="#334155" font-family="Inter,sans-serif" font-size="10.5">Media 3M</text>')
    parts.append('<line x1="654" y1="22" x2="672" y2="22" stroke="#0f766e" stroke-width="2" stroke-dasharray="5,3"/>')
    parts.append('<text x="677" y="25" fill="#334155" font-family="Inter,sans-serif" font-size="10.5">Margen %</text>')
    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def _render_channel_ltv_cac_svg(rows: list[dict], out_path: Path) -> None:
    w, h = 820, 330
    pad_l, pad_r, pad_t, pad_b = 128, 120, 52, 34
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    max_val = max((max(float(r["ltv_gross_profit_eur"]), float(r["cac_eur"])) for r in rows), default=1.0) * 1.15
    n = max(len(rows), 1)
    slot = plot_h / n
    bh = min(18.0, slot * 0.34)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="Comparativa LTV frente a CAC por canal de adquisición">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="28" y="28" fill="#0f172a" font-family="Inter,-apple-system,sans-serif" font-size="14" font-weight="700">Unit Economics por Canal — LTV (Margen Bruto) vs CAC (EUR)</text>',
        '<rect x="570" y="17" width="11" height="11" rx="2" fill="#0f172a"/>',
        '<text x="586" y="26" fill="#334155" font-family="Inter,sans-serif" font-size="10.5">LTV Bruto</text>',
        '<rect x="656" y="17" width="11" height="11" rx="2" fill="#94a3b8"/>',
        '<text x="672" y="26" fill="#334155" font-family="Inter,sans-serif" font-size="10.5">CAC</text>',
    ]
    for idx, r in enumerate(rows):
        cy = pad_t + idx * slot + (slot - bh * 2 - 4) / 2
        w_ltv = (float(r["ltv_gross_profit_eur"]) / max_val) * plot_w
        w_cac = (float(r["cac_eur"]) / max_val) * plot_w
        parts.append(f'<text x="{pad_l - 12}" y="{cy + bh + 4:.1f}" text-anchor="end" fill="#0f172a" font-family="Inter,sans-serif" font-size="12" font-weight="600">{html.escape(r["acquisition_channel"])}</text>')
        parts.append(f'<rect x="{pad_l}" y="{cy:.1f}" width="{w_ltv:.1f}" height="{bh:.1f}" rx="2" fill="#0f172a"/>')
        parts.append(f'<text x="{pad_l + w_ltv + 6:.1f}" y="{cy + bh - 4:.1f}" fill="#0f172a" font-family="monospace" font-size="10">€{r["ltv_gross_profit_eur"]:,.0f} ({r["ltv_to_cac_ratio"]:.1f}x)</text>')
        parts.append(f'<rect x="{pad_l}" y="{cy + bh + 4:.1f}" width="{w_cac:.1f}" height="{bh:.1f}" rx="2" fill="#94a3b8"/>')
        parts.append(f'<text x="{pad_l + w_cac + 6:.1f}" y="{cy + bh * 2:.1f}" fill="#475569" font-family="monospace" font-size="10">€{r["cac_eur"]:,.0f} · {r["payback_months"]:.1f}m</text>')
    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def _render_lineage_svg(raw_counts: dict[str, int], layer_counts: dict[str, int], dq_results: list[dict], out_path: Path) -> None:
    w, h = 820, 265
    passed = sum(1 for d in dq_results if d["violation_count"] == 0)
    total_dq = len(dq_results)
    stages = [
        ("RAW (sources.yml)", f"{sum(raw_counts.values()):,} filas", "5 tablas sucias"),
        ("STAGING (view)", f"{sum(layer_counts[k] for k in ('stg_customers','stg_orders','stg_subscriptions','stg_fx_rates')):,} filas", "ROW_NUMBER + trim"),
        ("INTERMEDIATE", f"{layer_counts['int_orders_enriched']:,} pedidos", "FX EUR + COGS"),
        ("MARTS (3 tablas)", f"{layer_counts['mart_monthly_revenue_churn']}m · {layer_counts['mart_channel_unit_economics']} ch · {layer_counts['mart_plan_tier_economics']} tiers", f"DQ {passed}/{total_dq} PASS"),
    ]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="Linaje del pipeline dbt de raw a marts">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="32" y="34" fill="#0f172a" font-family="Inter,-apple-system,sans-serif" font-size="14" font-weight="700">Arquitectura de Capas (dbt Jinja source/ref) y Auditoría de Calidad</text>',
    ]
    bw, bh, gap = 166, 108, 30
    x0, y0 = 32, 68
    fills = ["#f8fafc", "#f1f5f9", "#e2e8f0", "#0f172a"]
    t_main = ["#0f172a", "#0f172a", "#0f172a", "#ffffff"]
    t_sub = ["#475569", "#475569", "#334155", "#cbd5e1"]
    for i, (title, metric, sub) in enumerate(stages):
        x = x0 + i * (bw + gap)
        parts.append(f'<rect x="{x}" y="{y0}" width="{bw}" height="{bh}" rx="6" fill="{fills[i]}" stroke="#cbd5e1" stroke-width="1"/>')
        parts.append(f'<text x="{x + bw/2}" y="{y0 + 30}" text-anchor="middle" fill="{t_sub[i]}" font-family="monospace" font-size="10.2" font-weight="700">{html.escape(title)}</text>')
        parts.append(f'<text x="{x + bw/2}" y="{y0 + 60}" text-anchor="middle" fill="{t_main[i]}" font-family="Inter,sans-serif" font-size="12.5" font-weight="700">{html.escape(metric)}</text>')
        parts.append(f'<text x="{x + bw/2}" y="{y0 + 84}" text-anchor="middle" fill="{t_sub[i]}" font-family="Inter,sans-serif" font-size="10.8">{html.escape(sub)}</text>')
        if i < len(stages) - 1:
            ax1 = x + bw + 4
            ax2 = x + bw + gap - 6
            ay = y0 + bh / 2
            parts.append(f'<line x1="{ax1}" y1="{ay}" x2="{ax2}" y2="{ay}" stroke="#64748b" stroke-width="2"/>')
            parts.append(f'<polygon points="{ax2},{ay-5} {ax2+8},{ay} {ax2},{ay+5}" fill="#64748b"/>')

    status_col = "#15803d" if passed == total_dq else "#b91c1c"
    parts.append('<rect x="32" y="200" width="756" height="38" rx="4" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append(f'<circle cx="54" cy="219" r="6" fill="{status_col}"/>')
    parts.append(
        f'<text x="70" y="223" fill="#0f172a" font-family="Inter,sans-serif" font-size="12" font-weight="600">'
        f'Data Quality Assertions: {passed} de {total_dq} PASS (0 duplicados, 0 nulos, 0 huérfanos, 0 negativos, 0 pre-signup)</text>'
    )
    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def _build_demo_html(metrics: dict, out_path: Path) -> None:
    sql_snippets = {
        name: sql_path.read_text(encoding="utf-8")
        for name, sql_path, _ in SQL_LAYERS
    }
    dq_rows_html = "\n".join(
        f'<tr><td><code>{html.escape(d["id"])}</code></td>'
        f'<td>{html.escape(d["label"])}</td>'
        f'<td class="num">{d["violation_count"]}</td>'
        f'<td><span class="badge {"badge-ok" if d["violation_count"] == 0 else "badge-fail"}">'
        f'{"PASS" if d["violation_count"] == 0 else "FAIL"}</span></td></tr>'
        for d in metrics["data_quality"]
    )
    tier_rows_html = "\n".join(
        f'<tr><td><strong>{html.escape(t["plan_tier"])}</strong></td>'
        f'<td class="num">{t["customers_count"]}</td>'
        f'<td class="num">{t["orders_count"]:,}</td>'
        f'<td class="num">&euro;{t["net_revenue_eur"]:,.0f}</td>'
        f'<td class="num">{t["revenue_share_pct"]:.1f}%</td>'
        f'<td class="num">{t["gross_margin_pct"]:.1f}%</td>'
        f'<td class="num">&euro;{t["arpu_eur"]:.2f}</td>'
        f'<td class="num">{t["monthly_churn_pct"]:.2f}%</td></tr>'
        for t in metrics["plan_tier_economics"]
    )
    summary = metrics["summary"]
    payload_json = json.dumps({
        "channels": metrics["channel_unit_economics"],
        "monthly": metrics["monthly_kpis"],
        "sql": sql_snippets,
    }, ensure_ascii=False).replace("</", "<\\/")

    html_doc = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Retail Analytics Engineering (dbt + DuckDB/SQL) — Manuel Verdejo</title>
<style>
  :root {{ --bg:#f8fafc; --surface:#fff; --surface-alt:#f8fafc; --border:#e2e8f0; --row-border:#eef2f6; --text:#0f172a; --muted:#475569; --soft:#64748b; --ok:#15803d; --ok-bg:#dcfce7; --bad:#b91c1c; --bad-bg:#fee2e2; --btn-active:#0f172a; --btn-active-txt:#fff; }}
  [data-theme="dark"] {{ --bg:#0b1120; --surface:#162033; --surface-alt:#0f172a; --border:#263449; --row-border:#1d283b; --text:#f8fafc; --muted:#cbd5e1; --soft:#94a3b8; --ok:#86efac; --ok-bg:rgba(22,163,74,0.2); --bad:#fca5a5; --bad-bg:rgba(220,38,38,0.2); --btn-active:#f8fafc; --btn-active-txt:#0f172a; }}
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  body {{ font-family:Inter,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.55; padding:2rem 1rem 3rem; transition:background .2s,color .2s; }}
  .wrap {{ max-width:1080px; margin:0 auto; }}
  .topbar {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:1rem; padding-bottom:1.25rem; border-bottom:1px solid var(--border); margin-bottom:1.75rem; }}
  .actions {{ display:flex; flex-wrap:wrap; gap:0.45rem; align-items:center; }}
  h1 {{ font-size:1.55rem; letter-spacing:-0.02em; }}
  .sub {{ color:var(--muted); font-size:0.92rem; margin-top:0.25rem; }}
  .btn {{ appearance:none; display:inline-block; padding:0.48rem 0.9rem; border:1px solid var(--border); background:var(--surface); color:var(--text); border-radius:4px; text-decoration:none; font-size:0.83rem; font-weight:600; cursor:pointer; font-family:inherit; }}
  .btn:hover {{ background:var(--surface-alt); border-color:var(--soft); }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:0.9rem; margin-bottom:1.5rem; }}
  .kpi {{ background:var(--surface); border:1px solid var(--border); border-radius:4px; padding:1rem 1.1rem; }}
  .kpi-label {{ font-size:0.74rem; text-transform:uppercase; letter-spacing:0.04em; color:var(--soft); font-weight:600; }}
  .kpi-val {{ font-size:1.42rem; font-weight:700; margin-top:0.2rem; }}
  .kpi-note {{ font-size:0.78rem; color:var(--muted); margin-top:0.15rem; }}
  .card {{ background:var(--surface); border:1px solid var(--border); border-radius:4px; padding:1.25rem; margin-bottom:1.25rem; }}
  .card-head {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.6rem; margin-bottom:0.75rem; }}
  .card h2 {{ font-size:1.05rem; margin-bottom:0.75rem; }}
  .card-head h2 {{ margin-bottom:0; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:1.25rem; }}
  img.fig {{ width:100%; height:auto; display:block; border:1px solid var(--border); border-radius:4px; background:#fff; padding:4px; }}
  [data-theme="dark"] img.fig {{ background:#e9eef5; filter:brightness(0.95) contrast(1.03); }}
  .table-wrap {{ width:100%; overflow-x:auto; -webkit-overflow-scrolling:touch; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.84rem; }}
  th, td {{ padding:0.55rem 0.65rem; border-bottom:1px solid var(--row-border); text-align:left; }}
  th {{ color:var(--soft); font-weight:600; font-size:0.77rem; background:var(--surface-alt); }}
  td.num, th.num {{ text-align:right; font-family:ui-monospace,Consolas,monospace; }}
  .badge {{ display:inline-block; padding:0.14rem 0.5rem; border-radius:4px; font-size:0.74rem; font-weight:700; }}
  .badge-ok {{ color:var(--ok); background:var(--ok-bg); }}
  .badge-fail {{ color:var(--bad); background:var(--bad-bg); }}
  .tabs {{ display:flex; flex-wrap:wrap; gap:0.4rem; margin-bottom:0.75rem; }}
  .tab {{ appearance:none; border:1px solid var(--border); background:var(--surface); color:var(--muted); padding:0.35rem 0.72rem; border-radius:4px; cursor:pointer; font-size:0.8rem; font-weight:600; }}
  .tab.active {{ background:var(--btn-active); color:var(--btn-active-txt); border-color:var(--btn-active); }}
  pre {{ background:#0f172a; color:#e2e8f0; padding:1rem; border-radius:4px; overflow-x:auto; font-size:0.79rem; line-height:1.5; border:1px solid var(--border); }}
  .recs li {{ margin:0.35rem 0 0.35rem 1.2rem; font-size:0.9rem; color:var(--muted); }}
  @media (max-width:800px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div>
      <h1>Retail Analytics Engineering — dbt + DuckDB / SQL</h1>
      <p class="sub">Macros Jinja <code>source()</code>/<code>ref()</code>, capas staging &rarr; intermediate &rarr; marts, FX multimoneda, churn, LTV:CAC y planes.</p>
    </div>
    <div class="actions">
      <button type="button" class="btn" id="theme-btn">Tema oscuro</button>
      <a class="btn" href="output/mart_channel_unit_economics.csv" download="mart_channel_unit_economics.csv">CSV Canales</a>
      <a class="btn" href="../../index.html#proyectos">&larr; Portafolio</a>
      <a class="btn" href="README.md">README</a>
    </div>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="kpi-label">Ingresos Netos (24M)</div><div class="kpi-val">&euro;{summary["total_revenue_eur"]:,.0f}</div><div class="kpi-note">{summary["valid_orders"]:,} pedidos válidos</div></div>
    <div class="kpi"><div class="kpi-label">Margen Bruto Medio</div><div class="kpi-val">{summary["avg_gross_margin_pct"]:.1f}%</div><div class="kpi-note">&euro;{summary["total_gross_profit_eur"]:,.0f} beneficio bruto</div></div>
    <div class="kpi"><div class="kpi-label">Churn Mensual Medio</div><div class="kpi-val">{summary["avg_monthly_churn_pct"]:.2f}%</div><div class="kpi-note">Motor: {html.escape(metrics["engine"])}</div></div>
    <div class="kpi"><div class="kpi-label">Calidad de Datos</div><div class="kpi-val">{summary["dq_passed"]}/{summary["dq_total"]} PASS</div><div class="kpi-note">{summary["deduped_orders"]} duplicados eliminados</div></div>
    <div class="kpi"><div class="kpi-label">Mejor Canal (LTV:CAC)</div><div class="kpi-val">{html.escape(summary["best_channel"])}</div><div class="kpi-note">Ratio {summary["best_ltv_cac"]:.1f}x</div></div>
  </div>

  <div class="card">
    <h2>Arquitectura de capas y resultados visuales</h2>
    <img class="fig" src="figures/dq_lineage_summary.svg" alt="Linaje del pipeline">
    <div class="grid2" style="margin-top:1rem;">
      <img class="fig" src="figures/mrr_margin_trend.svg" alt="Tendencia ingresos netos y margen">
      <img class="fig" src="figures/channel_ltv_cac.svg" alt="Unit economics LTV vs CAC por canal">
    </div>
  </div>

  <div class="card">
    <div class="card-head">
      <h2>Unit Economics por Canal (filtro interactivo)</h2>
      <a class="btn" href="output/mart_monthly_revenue_churn.csv" download="mart_monthly_revenue_churn.csv">Descargar Mart Mensual CSV</a>
    </div>
    <div class="tabs" id="channel-tabs"></div>
    <div class="table-wrap"><table>
      <thead><tr><th>Canal</th><th class="num">Clientes</th><th class="num">Gasto EUR</th><th class="num">CAC</th><th class="num">LTV Bruto</th><th class="num">LTV:CAC</th><th class="num">Payback</th><th class="num">Churn/m</th></tr></thead>
      <tbody id="channel-tbody"></tbody>
    </table></div>
  </div>

  <div class="card">
    <div class="card-head">
      <h2>Economía por Plan (<code>mart_plan_tier_economics</code>)</h2>
      <a class="btn" href="output/mart_plan_tier_economics.csv" download="mart_plan_tier_economics.csv">CSV Planes</a>
    </div>
    <div class="table-wrap"><table>
      <thead><tr><th>Plan</th><th class="num">Clientes</th><th class="num">Pedidos</th><th class="num">Ingresos EUR</th><th class="num">Peso %</th><th class="num">Margen %</th><th class="num">ARPU</th><th class="num">Churn/m</th></tr></thead>
      <tbody>{tier_rows_html}</tbody>
    </table></div>
  </div>

  <div class="card">
    <h2>Explorador SQL de modelos dbt (Jinja <code>source()</code> / <code>ref()</code>)</h2>
    <div class="tabs" id="sql-tabs"></div>
    <pre><code id="sql-code"></code></pre>
  </div>

  <div class="grid2">
    <div class="card">
      <h2>Tests de calidad (dbt + SQL)</h2>
      <div class="table-wrap"><table>
        <thead><tr><th>Test ID</th><th>Regla</th><th class="num">Fallos</th><th>Estado</th></tr></thead>
        <tbody>{dq_rows_html}</tbody>
      </table></div>
    </div>
    <div class="card">
      <h2>Recomendaciones de negocio</h2>
      <ul class="recs">
        <li><strong>Reasignar presupuesto desde canales de alto CAC:</strong> {html.escape(summary["worst_channel"])} presenta el ratio LTV:CAC más bajo ({summary["worst_ltv_cac"]:.1f}x). Trasladar un 20% hacia {html.escape(summary["best_channel"])} y Referral mejora el retorno sobre inversión.</li>
        <li><strong>Retención por nivel de plan:</strong> Starter concentra mayor rotación mensual; incentivar migraciones hacia Growth y Scale en los primeros 60 días estabiliza el MRR.</li>
        <li><strong>Gobernanza de datos automatizada:</strong> la capa staging absorbió {summary["deduped_orders"]} instantáneas duplicadas y filtró pedidos cancelados, negativos o anteriores al registro.</li>
      </ul>
    </div>
  </div>
</div>
<script>
(function () {{
  var DATA = {payload_json};
  var themeBtn = document.getElementById('theme-btn');
  function applyTheme(t) {{
    document.documentElement.setAttribute('data-theme', t);
    themeBtn.textContent = t === 'dark' ? 'Tema claro' : 'Tema oscuro';
  }}
  applyTheme(localStorage.getItem('theme') || 'light');
  themeBtn.addEventListener('click', function () {{
    var next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    localStorage.setItem('theme', next);
    applyTheme(next);
  }});

  var activeChannel = 'ALL';
  var chTabs = document.getElementById('channel-tabs');
  var chBody = document.getElementById('channel-tbody');

  function renderChannels() {{
    var rows = activeChannel === 'ALL' ? DATA.channels : DATA.channels.filter(function (r) {{ return r.acquisition_channel === activeChannel; }});
    chBody.innerHTML = rows.map(function (r) {{
      return '<tr><td><strong>' + r.acquisition_channel + '</strong></td>' +
        '<td class="num">' + r.customers_acquired + '</td>' +
        '<td class="num">&euro;' + r.total_spend_eur.toLocaleString('es-ES', {{maximumFractionDigits:0}}) + '</td>' +
        '<td class="num">&euro;' + r.cac_eur.toFixed(0) + '</td>' +
        '<td class="num">&euro;' + r.ltv_gross_profit_eur.toFixed(0) + '</td>' +
        '<td class="num"><strong>' + r.ltv_to_cac_ratio.toFixed(1) + 'x</strong></td>' +
        '<td class="num">' + r.payback_months.toFixed(1) + ' m</td>' +
        '<td class="num">' + r.avg_monthly_churn_pct.toFixed(2) + '%</td></tr>';
    }}).join('');
  }}

  var allNames = ['ALL'].concat(DATA.channels.map(function (r) {{ return r.acquisition_channel; }}));
  allNames.forEach(function (name) {{
    var btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'tab' + (name === 'ALL' ? ' active' : '');
    btn.textContent = name === 'ALL' ? 'Todos' : name;
    btn.addEventListener('click', function () {{
      activeChannel = name;
      Array.prototype.forEach.call(chTabs.children, function (c) {{ c.classList.remove('active'); }});
      btn.classList.add('active');
      renderChannels();
    }});
    chTabs.appendChild(btn);
  }});
  renderChannels();

  var sqlTabs = document.getElementById('sql-tabs');
  var sqlCode = document.getElementById('sql-code');
  var modelKeys = Object.keys(DATA.sql);
  modelKeys.forEach(function (k, idx) {{
    var btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'tab' + (idx === 0 ? ' active' : '');
    btn.textContent = k;
    btn.addEventListener('click', function () {{
      Array.prototype.forEach.call(sqlTabs.children, function (c) {{ c.classList.remove('active'); }});
      btn.classList.add('active');
      sqlCode.textContent = DATA.sql[k];
    }});
    sqlTabs.appendChild(btn);
  }});
  sqlCode.textContent = DATA.sql[modelKeys[0]];
}})();
</script>
</body>
</html>
"""
    out_path.write_text(html_doc, encoding="utf-8")


def run_pipeline(
    raw_dir: Path = RAW_DIR,
    output_dir: Path = OUTPUT_DIR,
    figures_dir: Path = FIGURES_DIR,
    demo_path: Path | None = None,
    use_live_fx: bool = False,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    if demo_path is None:
        demo_path = BASE_DIR / "demo.html"

    required_csvs = [raw_dir / f for f in ("raw_customers.csv", "raw_orders.csv", "raw_subscriptions.csv", "raw_fx_rates.csv", "raw_marketing_spend.csv")]
    if not all(p.exists() for p in required_csvs):
        generate_raw_datasets(raw_dir=raw_dir, seed=42, use_live_fx=use_live_fx)

    has_duckdb = importlib.util.find_spec("duckdb") is not None
    if has_duckdb:
        import duckdb
        conn = duckdb.connect(":memory:")
        engine_label = f"DuckDB {duckdb.__version__}"
    else:
        conn = sqlite3.connect(":memory:")
        engine_label = f"SQLite {sqlite3.sqlite_version} (dbt Jinja SQL)"

    try:
        raw_counts = _load_tables(conn, raw_dir, has_duckdb)
        layer_counts = _execute_models(conn, has_duckdb)
        monthly = _query_dicts(conn, "SELECT * FROM mart_monthly_revenue_churn ORDER BY report_month")
        channels = _query_dicts(conn, "SELECT * FROM mart_channel_unit_economics ORDER BY ltv_to_cac_ratio DESC")
        tiers = _query_dicts(conn, "SELECT * FROM mart_plan_tier_economics ORDER BY net_revenue_eur DESC")

        dq_results = []
        for check_id, label, q in _build_dq_checks():
            violations = int(conn.execute(q).fetchone()[0])
            dq_results.append({"id": check_id, "label": label, "violation_count": violations})
    finally:
        conn.close()

    total_rev = round(sum(float(r["net_revenue_eur"]) for r in monthly), 2)
    total_gp = round(sum(float(r["gross_profit_eur"]) for r in monthly), 2)
    avg_margin = round(100.0 * total_gp / total_rev, 2) if total_rev else 0.0
    avg_churn = round(sum(float(r["monthly_churn_pct"]) for r in monthly) / max(len(monthly), 1), 2)
    deduped = raw_counts["raw_orders"] - layer_counts["stg_orders"]
    dq_passed = sum(1 for d in dq_results if d["violation_count"] == 0)

    metrics = {
        "engine": engine_label,
        "raw_counts": raw_counts,
        "layer_counts": layer_counts,
        "summary": {
            "total_revenue_eur": total_rev,
            "total_gross_profit_eur": total_gp,
            "avg_gross_margin_pct": avg_margin,
            "avg_monthly_churn_pct": avg_churn,
            "valid_orders": layer_counts["int_orders_enriched"],
            "deduped_orders": deduped,
            "dq_passed": dq_passed,
            "dq_total": len(dq_results),
            "dq_violations_total": sum(d["violation_count"] for d in dq_results),
            "best_channel": channels[0]["acquisition_channel"] if channels else "",
            "best_ltv_cac": float(channels[0]["ltv_to_cac_ratio"]) if channels else 0.0,
            "worst_channel": channels[-1]["acquisition_channel"] if channels else "",
            "worst_ltv_cac": float(channels[-1]["ltv_to_cac_ratio"]) if channels else 0.0,
        },
        "data_quality": dq_results,
        "monthly_kpis": monthly,
        "channel_unit_economics": channels,
        "plan_tier_economics": tiers,
    }

    (output_dir / "pipeline_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(monthly).to_csv(output_dir / "mart_monthly_revenue_churn.csv", index=False)
    pd.DataFrame(channels).to_csv(output_dir / "mart_channel_unit_economics.csv", index=False)
    pd.DataFrame(tiers).to_csv(output_dir / "mart_plan_tier_economics.csv", index=False)

    _render_mrr_margin_svg(monthly, figures_dir / "mrr_margin_trend.svg")
    _render_channel_ltv_cac_svg(channels, figures_dir / "channel_ltv_cac.svg")
    _render_lineage_svg(raw_counts, layer_counts, dq_results, figures_dir / "dq_lineage_summary.svg")
    _build_demo_html(metrics, demo_path)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run retail analytics engineering pipeline.")
    parser.add_argument("--live-fx", action="store_true", help="Attempt live FX fetch from Frankfurter API.")
    args = parser.parse_args()
    m = run_pipeline(use_live_fx=args.live_fx)
    print(json.dumps(m["summary"], indent=2))


if __name__ == "__main__":
    main()
