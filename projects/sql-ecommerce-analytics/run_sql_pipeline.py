"""Execute SQL analytics engineering pipeline against SQLite and render SVG + HTML outputs."""

import argparse
import html
import json
import sqlite3
from pathlib import Path
import pandas as pd

from generate_dataset import generate_datasets

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SQL_DIR = BASE_DIR / "sql"
OUTPUT_DIR = BASE_DIR / "output"
FIGURES_DIR = BASE_DIR / "figures"
REPORTS_DIR = BASE_DIR / "reports"


def _load_csvs_to_sqlite(conn: sqlite3.Connection, data_dir: Path) -> None:
    for table, fname in [
        ("raw_customers", "customers.csv"),
        ("raw_products", "products.csv"),
        ("raw_orders", "orders.csv"),
        ("raw_order_items", "order_items.csv"),
    ]:
        df = pd.read_csv(data_dir / fname, keep_default_na=False)
        df.to_sql(table, conn, if_exists="replace", index=False)


def _render_monthly_revenue_svg(rows: list[dict], out_path: Path) -> None:
    w, h = 820, 340
    pad_l, pad_r, pad_t, pad_b = 72, 28, 42, 56
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    revs = [float(r["revenue_eur"]) for r in rows]
    rolls = [float(r["rolling_3m_avg_eur"]) for r in rows]
    max_val = max(revs + rolls) * 1.12 if rows else 1.0
    n = len(rows)
    bar_w = max(8.0, plot_w / max(n, 1) * 0.62)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="Tendencia de ingresos mensuales y media móvil 3M">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="72" y="26" fill="#111827" font-family="Inter,-apple-system,sans-serif" font-size="14" font-weight="700">Ingresos Mensuales y Media Móvil 3M (EUR)</text>',
    ]

    for i in range(5):
        y = pad_t + plot_h * (1 - i / 4)
        val = max_val * i / 4
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#ececec" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#71717a" font-family="monospace" font-size="10">{val/1000:.1f}k</text>')

    line_pts = []
    for idx, r in enumerate(rows):
        cx = pad_l + (idx + 0.5) * (plot_w / max(n, 1))
        bar_h = (float(r["revenue_eur"]) / max_val) * plot_h
        by = pad_t + plot_h - bar_h
        parts.append(
            f'<rect x="{cx - bar_w/2:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="2" fill="#1d4ed8" fill-opacity="0.72">'
            f'<title>{html.escape(r["order_month"])}: €{r["revenue_eur"]:,.2f}</title></rect>'
        )
        ry = pad_t + plot_h - (float(r["rolling_3m_avg_eur"]) / max_val) * plot_h
        line_pts.append(f"{cx:.1f},{ry:.1f}")

        if idx % 3 == 0 or idx == n - 1:
            parts.append(f'<text x="{cx:.1f}" y="{h - 24}" text-anchor="middle" fill="#71717a" font-family="monospace" font-size="10">{html.escape(r["order_month"][2:])}</text>')

    if len(line_pts) > 1:
        parts.append(f'<polyline fill="none" stroke="#dc2626" stroke-width="2.5" points="{" ".join(line_pts)}"/>')

    parts.append('<rect x="540" y="14" width="12" height="12" rx="2" fill="#1d4ed8"/>')
    parts.append('<text x="558" y="24" fill="#374151" font-family="Inter,sans-serif" font-size="11">Ingreso Mensual</text>')
    parts.append('<line x1="665" y1="20" x2="685" y2="20" stroke="#dc2626" stroke-width="2.5"/>')
    parts.append('<text x="692" y="24" fill="#374151" font-family="Inter,sans-serif" font-size="11">Media 3M</text>')
    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def _render_rfm_svg(rows: list[dict], out_path: Path) -> None:
    w, h = 820, 310
    pad_l, pad_r, pad_t, pad_b = 155, 90, 46, 30
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    max_rev = max((float(r["total_revenue_eur"]) for r in rows), default=1.0) * 1.15
    colors = ["#1d4ed8", "#0f766e", "#475569", "#d97706", "#6b7280"]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="Segmentación RFM por contribución a ingresos">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="28" y="28" fill="#111827" font-family="Inter,-apple-system,sans-serif" font-size="14" font-weight="700">Segmentación RFM — Contribución a Ingresos (EUR &amp; %)</text>',
    ]
    n = max(len(rows), 1)
    slot = plot_h / n
    bar_h = min(32.0, slot * 0.62)

    for idx, r in enumerate(rows):
        cy = pad_t + idx * slot + (slot - bar_h) / 2
        bw = (float(r["total_revenue_eur"]) / max_rev) * plot_w
        col = colors[idx % len(colors)]
        parts.append(f'<text x="{pad_l - 12}" y="{cy + bar_h * 0.68:.1f}" text-anchor="end" fill="#111827" font-family="Inter,sans-serif" font-size="12" font-weight="600">{html.escape(r["rfm_segment"])}</text>')
        parts.append(f'<rect x="{pad_l}" y="{cy:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="3" fill="{col}"/>')
        label = f'€{r["total_revenue_eur"]/1000:.1f}k ({r["revenue_share_pct"]:.1f}%)'
        parts.append(f'<text x="{pad_l + bw + 8:.1f}" y="{cy + bar_h * 0.68:.1f}" fill="#3f3f46" font-family="monospace" font-size="11">{html.escape(label)}</text>')

    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def _render_cohort_svg(rows: list[dict], out_path: Path) -> None:
    w, h = 820, 316
    pad_l, pad_r, pad_t, pad_b = 70, 36, 58, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="Curva de retención de cohortes M0 a M6">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="70" y="24" fill="#111827" font-family="Inter,-apple-system,sans-serif" font-size="14" font-weight="700">Retención Media de Cohortes (Meses 0 a 6)</text>',
    ]
    for pct in (0, 25, 50, 75, 100):
        y = pad_t + plot_h * (1 - pct / 100)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#ececec" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#71717a" font-family="monospace" font-size="10">{pct}%</text>')

    pts = []
    n = max(len(rows) - 1, 1)
    for idx, r in enumerate(rows):
        cx = pad_l + (idx / n) * plot_w
        val = float(r["avg_retention_pct"])
        cy = pad_t + plot_h * (1 - val / 100.0)
        pts.append((cx, cy, val, r["month_index"]))

    if len(pts) > 1:
        line_str = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts)
        parts.append(f'<polyline fill="none" stroke="#0f766e" stroke-width="2.5" points="{line_str}"/>')

    for x, y, val, midx in pts:
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.8" fill="#0f766e" stroke="#ffffff" stroke-width="1.5"/>')
        parts.append(f'<text x="{x:.1f}" y="{max(40.0, y - 12):.1f}" text-anchor="middle" fill="#0f766e" font-family="monospace" font-size="11" font-weight="700">{val:.1f}%</text>')
        parts.append(f'<text x="{x:.1f}" y="{h - 18}" text-anchor="middle" fill="#71717a" font-family="monospace" font-size="11">M{midx}</text>')

    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def _render_html_report(metrics: dict, sql_texts: dict[str, str], out_path: Path) -> None:
    summary = metrics["summary"]
    monthly_rows = metrics["monthly_kpis"]
    rfm_rows = metrics["rfm_segments"]
    dq_rows = metrics["data_quality"]

    def _fmt_mom(val):
        return "—" if val is None else f"{val:+.2f}%"

    monthly_tr = "\n".join(
        f"<tr><td>{html.escape(r['order_month'])}</td><td>{r['orders_count']}</td><td>{r['active_customers']}</td>"
        f"<td>€{r['revenue_eur']:,.2f}</td><td>€{r['aov_eur']:,.2f}</td>"
        f"<td>{_fmt_mom(r['mom_growth_pct'])}</td>"
        f"<td>€{r['ytd_revenue_eur']:,.2f}</td></tr>"
        for r in monthly_rows[-12:]
    )
    rfm_tr = "\n".join(
        f"<tr data-segment='{html.escape(r['rfm_segment'])}'><td><strong>{html.escape(r['rfm_segment'])}</strong></td><td>{r['customers_count']}</td>"
        f"<td>{r['avg_recency_days']} d</td><td>{r['avg_frequency']}</td>"
        f"<td>€{r['total_revenue_eur']:,.2f}</td><td>{r['revenue_share_pct']:.2f}%</td></tr>"
        for r in rfm_rows
    )
    total_violations = sum(int(r["violation_count"]) for r in dq_rows)
    dq_tr = "\n".join(
        f"<tr><td><code>{html.escape(r['check_name'])}</code></td><td>{r['violation_count']}</td>"
        f"<td>{'<span class=\"badge-ok\">PASS</span>' if int(r['violation_count']) == 0 else '<span class=\"badge-fail\">FAIL</span>'}</td></tr>"
        for r in dq_rows
    )
    dq_kpi_border = "#10b981" if total_violations == 0 else "#ef4444"
    dq_kpi_label = f"{total_violations} fallos" if total_violations != 1 else "1 fallo"
    sql_blocks = "\n".join(
        f"<details class='sql-box'><summary>{html.escape(name)}</summary><pre><code>{html.escape(txt)}</code></pre></details>"
        for name, txt in sql_texts.items()
    )

    doc = f"""<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Informe SQL &amp; Analytics Engineering — E-Commerce</title>
    <style>
        :root {{
            --bg: #f8fafc; --surface: #ffffff; --raised: #f1f5f9; --border: #e2e8f0;
            --text: #0f172a; --muted: #64748b; --sec: #334155; --accent: #1d4ed8; --ok: #15803d;
        }}
        [data-theme="dark"] {{
            --bg: #0b1120; --surface: #162033; --raised: #0f172a; --border: #263449;
            --text: #f8fafc; --muted: #94a3b8; --sec: #cbd5e1; --accent: #93c5fd; --ok: #86efac;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; background: var(--bg); color: var(--text); line-height: 1.6; transition: background .2s, color .2s; }}
        a {{ color: inherit; text-decoration: none; }}
        :where(a, summary, button, select):focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}
        .topbar {{ background: var(--surface); border-bottom: 1px solid var(--border); padding: 1rem 1.5rem; position: sticky; top: 0; z-index: 20; }}
        .topbar-inner {{ max-width: 1120px; margin: 0 auto; display: flex; justify-content: space-between; align-items: center; gap: 1rem; flex-wrap: wrap; }}
        .topbar-actions {{ display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap; }}
        .btn {{ appearance: none; background: var(--surface); color: var(--text); border: 1px solid var(--border); padding: 0.45rem 0.9rem; border-radius: 4px; font-size: 0.85rem; font-weight: 600; cursor: pointer; font-family: inherit; }}
        .btn:hover {{ border-color: var(--muted); background: var(--raised); }}
        .container {{ max-width: 1120px; margin: 0 auto; padding: 2rem 1.5rem 3rem; }}
        .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 1rem; margin-bottom: 1.75rem; }}
        .kpi {{ background: var(--surface); border: 1px solid var(--border); border-radius: 4px; padding: 1rem 1.2rem; }}
        .kpi-label {{ font-family: monospace; font-size: 0.72rem; text-transform: uppercase; color: var(--muted); font-weight: 600; }}
        .kpi-val {{ font-size: 1.55rem; font-weight: 700; margin: 0.2rem 0; }}
        .kpi-sub {{ font-size: 0.82rem; color: var(--sec); }}
        .card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 4px; padding: 1.35rem; margin-bottom: 1.5rem; }}
        .card h2 {{ font-size: 1.05rem; margin-bottom: 0.35rem; }}
        .card p.sub {{ font-size: 0.86rem; color: var(--muted); margin-bottom: 1rem; }}
        .chart-img {{ width: 100%; border-radius: 4px; border: 1px solid var(--border); display: block; margin-bottom: 1.25rem; background: #fff; padding: 4px; }}
        [data-theme="dark"] .chart-img {{ background: #e9eef5; filter: brightness(0.95) contrast(1.03); }}
        table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
        caption {{ text-align: left; font-size: 0.78rem; color: var(--muted); margin-bottom: 0.5rem; }}
        th, td {{ padding: 0.65rem 0.8rem; border-bottom: 1px solid var(--border); text-align: left; }}
        th {{ background: var(--raised); color: var(--muted); font-family: monospace; font-size: 0.73rem; text-transform: uppercase; }}
        .badge-ok {{ background: #eef6f0; color: #2f6f4e; padding: 0.12rem 0.5rem; border-radius: 4px; font-size: 0.74rem; font-weight: 700; }}
        .badge-fail {{ background: #f9ece6; color: #9a3412; padding: 0.12rem 0.5rem; border-radius: 4px; font-size: 0.74rem; font-weight: 700; }}
        [data-theme="dark"] .badge-ok {{ background: rgba(22,163,74,0.2); color: #86efac; }}
        [data-theme="dark"] .badge-fail {{ background: rgba(220,38,38,0.2); color: #fca5a5; }}
        .sql-box {{ background: var(--raised); border: 1px solid var(--border); border-radius: 4px; margin-bottom: 0.75rem; padding: 0.65rem 0.9rem; }}
        .sql-box summary {{ cursor: pointer; font-weight: 600; font-size: 0.88rem; }}
        .sql-box pre {{ margin-top: 0.75rem; overflow-x: auto; font-size: 0.8rem; color: var(--text); }}
    </style>
</head>
<body>
    <header class="topbar">
        <div class="topbar-inner">
            <div>
                <h1 style="font-size:1.15rem;font-weight:800;">SQL &amp; Analytics Engineering — Informe E-Commerce (2024–2025)</h1>
                <p style="font-size:0.84rem;color:var(--muted);">Pipeline relacional SQLite · Deduplicación, Window Functions, Cohortes, RFM y Tests de Calidad</p>
            </div>
            <div class="topbar-actions">
                <button type="button" class="btn" id="theme-btn">Tema oscuro</button>
                <a href="../../../index.html" class="btn">Volver al Portfolio</a>
            </div>
        </div>
    </header>
    <main class="container">
        <section class="kpis">
            <div class="kpi"><div class="kpi-label">Ingresos Netos (24M)</div><div class="kpi-val">€{summary['total_revenue_eur']:,.0f}</div><div class="kpi-sub">Margen bruto: €{summary['total_margin_eur']:,.0f}</div></div>
            <div class="kpi" style="border-left-color:#38bdf8;"><div class="kpi-label">Pedidos Completados</div><div class="kpi-val">{summary['clean_orders_count']:,}</div><div class="kpi-sub">AOV medio: €{summary['overall_aov_eur']:,.2f}</div></div>
            <div class="kpi" style="border-left-color:var(--ok);"><div class="kpi-label">Clientes Activos (RFM)</div><div class="kpi-val">{summary['active_customers']}</div><div class="kpi-sub">Retención M1: {summary['m1_retention_pct']:.1f}%</div></div>
            <div class="kpi" style="border-left-color:{dq_kpi_border};"><div class="kpi-label">Auditoría de Calidad</div><div class="kpi-val">{dq_kpi_label}</div><div class="kpi-sub">{summary['duplicates_removed']} duplicados y {summary['negative_items_filtered']} registros inválidos filtrados</div></div>
        </section>

        <section class="card">
            <h2>1. Tendencia de Ingresos Mensuales y Media Móvil (Window Functions)</h2>
            <p class="sub">Calculado directamente desde <code>sql/02_revenue_window_kpis.sql</code> usando <code>LAG()</code> y <code>SUM/AVG() OVER</code> (tabla: últimos 12 meses).</p>
            <img class="chart-img" src="../figures/monthly_revenue_trend.svg" alt="Tendencia mensual de ingresos">
            <div style="overflow-x:auto;">
                <table>
                    <caption>KPIs mensuales de los últimos 12 meses</caption>
                    <thead><tr><th scope="col">Mes</th><th scope="col">Pedidos</th><th scope="col">Clientes</th><th scope="col">Ingresos</th><th scope="col">AOV</th><th scope="col">MoM %</th><th scope="col">YTD</th></tr></thead>
                    <tbody>{monthly_tr}</tbody>
                </table>
            </div>
        </section>

        <section class="card">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.75rem;">
                <div>
                    <h2>2. Segmentación de Clientes RFM (NTILE)</h2>
                    <p class="sub">Resultados de <code>sql/04_rfm_segmentation.sql</code> sobre recencia, frecuencia y valor monetario.</p>
                </div>
                <select id="rfm-filter" aria-label="Filtrar segmento RFM" style="background:var(--surface);border:1px solid var(--border);border-radius:5px;padding:0.4rem 0.75rem;font-size:0.84rem;color:var(--text);">
                    <option value="all">Todos los segmentos</option>
                    <option value="Champions">Champions</option>
                    <option value="Loyal">Loyal</option>
                    <option value="Potential Loyalist">Potential Loyalist</option>
                    <option value="At Risk">At Risk</option>
                    <option value="Hibernating">Hibernating</option>
                </select>
            </div>
            <img class="chart-img" src="../figures/rfm_segmentation.svg" alt="Segmentación RFM">
            <div style="overflow-x:auto;">
                <table>
                    <caption>Distribución de clientes e ingresos por segmento RFM</caption>
                    <thead><tr><th scope="col">Segmento</th><th scope="col">Clientes</th><th scope="col">Recencia Media</th><th scope="col">Frecuencia Media</th><th scope="col">Ingresos</th><th scope="col">Cuota %</th></tr></thead>
                    <tbody>{rfm_tr}</tbody>
                </table>
            </div>
        </section>

        <section class="card">
            <h2>3. Retención de Cohortes de Adquisición (M0–M6)</h2>
            <p class="sub">Resultados de <code>sql/03_cohort_retention.sql</code> para cohortes maduras elegibles (≥ 6 meses desde la última fecha observada).</p>
            <img class="chart-img" src="../figures/cohort_retention.svg" alt="Curva de retención de cohortes">
        </section>

        <section class="card">
            <h2>4. Aserciones Automáticas de Calidad de Datos</h2>
            <p class="sub">Ejecutadas mediante <code>sql/05_data_quality_checks.sql</code> tras la capa de limpieza.</p>
            <div style="overflow-x:auto;">
                <table>
                    <caption>Resultados de aserciones SQL de integridad y calidad</caption>
                    <thead><tr><th scope="col">Aserción SQL</th><th scope="col">Incidencias</th><th scope="col">Estado</th></tr></thead>
                    <tbody>{dq_tr}</tbody>
                </table>
            </div>
        </section>

        <section class="card">
            <h2>5. Módulos SQL Ejecutados</h2>
            <p class="sub">Código SQL estándar auditable directamente desde este informe.</p>
            {sql_blocks}
        </section>
    </main>
    <script>
        (function () {{
            var themeBtn = document.getElementById('theme-btn');
            function applyTheme(t) {{
                document.documentElement.setAttribute('data-theme', t);
                if (themeBtn) themeBtn.textContent = t === 'dark' ? 'Tema claro' : 'Tema oscuro';
            }}
            applyTheme(localStorage.getItem('theme') || 'light');
            if (themeBtn) {{
                themeBtn.addEventListener('click', function () {{
                    var next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
                    localStorage.setItem('theme', next);
                    applyTheme(next);
                }});
            }}
            var sel = document.getElementById('rfm-filter');
            if (!sel) return;
            sel.addEventListener('change', function () {{
                var val = sel.value;
                document.querySelectorAll('tr[data-segment]').forEach(function (tr) {{
                    tr.style.display = (val === 'all' || tr.dataset.segment === val) ? '' : 'none';
                }});
            }});
        }})();
    </script>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")


def run_pipeline(
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    figures_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> dict:
    in_data = Path(data_dir) if data_dir is not None else DATA_DIR
    out_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    fig_dir = Path(figures_dir) if figures_dir is not None else FIGURES_DIR
    rep_dir = Path(reports_dir) if reports_dir is not None else REPORTS_DIR

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    try:
        _load_csvs_to_sqlite(conn, in_data)

        sql_texts = {}
        for sql_file in sorted(SQL_DIR.glob("*.sql")):
            sql_texts[sql_file.name] = sql_file.read_text(encoding="utf-8")

        conn.executescript(sql_texts["01_clean_views.sql"])

        raw_orders_cnt = conn.execute("SELECT COUNT(*) FROM raw_orders").fetchone()[0]
        clean_orders_cnt = conn.execute("SELECT COUNT(*) FROM v_clean_orders").fetchone()[0]
        fact_orders_cnt = conn.execute("SELECT COUNT(DISTINCT order_id) FROM v_fact_order_items").fetchone()[0]
        neg_items_cnt = conn.execute("SELECT COUNT(*) FROM raw_order_items WHERE quantity <= 0").fetchone()[0]
        dup_cnt = conn.execute("SELECT COUNT(*) - COUNT(DISTINCT order_id) FROM raw_orders").fetchone()[0]

        monthly_kpis = [dict(r) for r in conn.execute(sql_texts["02_revenue_window_kpis.sql"]).fetchall()]
        cohort_retention = [dict(r) for r in conn.execute(sql_texts["03_cohort_retention.sql"]).fetchall()]
        rfm_segments = [dict(r) for r in conn.execute(sql_texts["04_rfm_segmentation.sql"]).fetchall()]
        data_quality = [dict(r) for r in conn.execute(sql_texts["05_data_quality_checks.sql"]).fetchall()]

        total_rev = round(sum(float(r["revenue_eur"]) for r in monthly_kpis), 2)
        total_margin = round(sum(float(r["margin_eur"]) for r in monthly_kpis), 2)
        active_customers = sum(int(r["customers_count"]) for r in rfm_segments)
        m1_ret = next((float(r["avg_retention_pct"]) for r in cohort_retention if int(r["month_index"]) == 1), 0.0)
        total_violations = sum(int(r["violation_count"]) for r in data_quality)

        metrics = {
            "summary": {
                "raw_orders_count": int(raw_orders_cnt),
                "clean_orders_count": int(clean_orders_cnt),
                "fact_orders_count": int(fact_orders_cnt),
                "duplicates_removed": int(dup_cnt),
                "negative_items_filtered": int(neg_items_cnt),
                "dq_violations_total": int(total_violations),
                "total_revenue_eur": total_rev,
                "total_margin_eur": total_margin,
                "overall_aov_eur": round(total_rev / max(fact_orders_cnt, 1), 2),
                "active_customers": int(active_customers),
                "m1_retention_pct": m1_ret,
            },
            "monthly_kpis": monthly_kpis,
            "cohort_retention": cohort_retention,
            "rfm_segments": rfm_segments,
            "data_quality": data_quality,
        }

        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        _render_monthly_revenue_svg(monthly_kpis, fig_dir / "monthly_revenue_trend.svg")
        _render_rfm_svg(rfm_segments, fig_dir / "rfm_segmentation.svg")
        _render_cohort_svg(cohort_retention, fig_dir / "cohort_retention.svg")
        _render_html_report(metrics, sql_texts, rep_dir / "sql_analytics_report.html")
        return metrics
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SQL E-Commerce Analytics pipeline.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--regenerate-data", action="store_true", help="Regenerate synthetic CSVs before running SQL.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.regenerate_data:
        generate_datasets(data_dir=args.data_dir, seed=args.seed)

    res = run_pipeline(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        figures_dir=args.figures_dir,
        reports_dir=args.reports_dir,
    )
    print("SQL Pipeline completed:", json.dumps(res["summary"], indent=2))


if __name__ == "__main__":
    main()
