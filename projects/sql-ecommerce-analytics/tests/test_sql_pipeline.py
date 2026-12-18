"""Automated pytest suite for the SQL & Analytics Engineering pipeline."""

import sys
from pathlib import Path
import pandas as pd

PROJ_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))

from generate_dataset import generate_datasets  # noqa: E402
from run_sql_pipeline import run_pipeline  # noqa: E402


def test_sql_pipeline_end_to_end(tmp_path):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "output"
    fig_dir = tmp_path / "figures"
    rep_dir = tmp_path / "reports"

    generate_datasets(data_dir=data_dir, seed=42)
    metrics = run_pipeline(
        data_dir=data_dir,
        output_dir=out_dir,
        figures_dir=fig_dir,
        reports_dir=rep_dir,
    )

    # 1. All 7 data quality assertions must report zero violations
    dq = metrics["data_quality"]
    assert len(dq) == 7
    for check in dq:
        assert check["violation_count"] == 0, f"Failed check: {check}"
    assert metrics["summary"]["dq_violations_total"] == 0

    # 2. Monthly KPIs cover 24 months (2024-01 .. 2025-12) with valid MoM % after M1
    monthly = metrics["monthly_kpis"]
    assert len(monthly) == 24
    assert monthly[0]["mom_growth_pct"] is None
    assert all(r["mom_growth_pct"] is not None for r in monthly[1:])
    assert all(r["revenue_eur"] > 0 for r in monthly)

    # 3. RFM segments sum cleanly to active customers and ~100% revenue share
    rfm = metrics["rfm_segments"]
    assert len(rfm) >= 4
    assert sum(r["customers_count"] for r in rfm) == metrics["summary"]["active_customers"]
    assert abs(sum(r["revenue_share_pct"] for r in rfm) - 100.0) < 0.15

    # 4. Cohort retention M0 must be 100.0%
    cohorts = metrics["cohort_retention"]
    assert cohorts[0]["month_index"] == 0
    assert cohorts[0]["avg_retention_pct"] == 100.0

    # 5. Visual & HTML artifacts exist and report PASS
    for p in [
        out_dir / "metrics.json",
        fig_dir / "monthly_revenue_trend.svg",
        fig_dir / "rfm_segmentation.svg",
        fig_dir / "cohort_retention.svg",
        rep_dir / "sql_analytics_report.html",
    ]:
        assert p.exists() and p.stat().st_size > 200, f"Missing or empty output: {p}"
    html_text = (rep_dir / "sql_analytics_report.html").read_text(encoding="utf-8")
    assert "0 fallos" in html_text
    assert '<span class="badge-ok">PASS</span>' in html_text
    assert '<span class="badge-fail">' not in html_text


def test_sql_pipeline_detects_dq_failures(tmp_path):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "output"
    fig_dir = tmp_path / "figures"
    rep_dir = tmp_path / "reports"

    generate_datasets(data_dir=data_dir, seed=42)

    # Inject orphan customer order, pre-signup order, and orphan order_item product
    orders = pd.read_csv(data_dir / "orders.csv")
    customers = pd.read_csv(data_dir / "customers.csv")
    items = pd.read_csv(data_dir / "order_items.csv")

    bad_orders = pd.DataFrame([
        {
            "order_id": 999901,
            "customer_id": 99999,  # orphan customer
            "order_date": "2025-05-01",
            "status": "completed",
            "channel": "Web",
            "updated_at": "2025-05-01 12:00:00",
        },
        {
            "order_id": 999902,
            "customer_id": int(customers.iloc[0]["customer_id"]),
            "order_date": "2020-01-01",  # before signup_date
            "status": "completed",
            "channel": "Web",
            "updated_at": "2020-01-01 12:00:00",
        },
    ])
    pd.concat([orders, bad_orders], ignore_index=True).to_csv(data_dir / "orders.csv", index=False)

    bad_items = pd.DataFrame([
        {
            "order_item_id": 999901,
            "order_id": 999902,
            "product_id": 99999,  # orphan product
            "quantity": 1,
            "unit_price": 50.0,
            "discount_pct": 0.0,
        },
        {
            "order_item_id": 999902,
            "order_id": 888888,  # orphan order
            "product_id": 1,
            "quantity": 1,
            "unit_price": 50.0,
            "discount_pct": 0.0,
        },
    ])
    pd.concat([items, bad_items], ignore_index=True).to_csv(data_dir / "order_items.csv", index=False)

    metrics = run_pipeline(
        data_dir=data_dir,
        output_dir=out_dir,
        figures_dir=fig_dir,
        reports_dir=rep_dir,
    )
    dq_map = {r["check_name"]: r["violation_count"] for r in metrics["data_quality"]}
    assert dq_map["orphan_order_customers"] >= 1
    assert dq_map["orphan_order_item_products"] >= 1
    assert dq_map["orphan_order_item_orders"] >= 1
    assert dq_map["orders_before_signup"] >= 1
    assert metrics["summary"]["dq_violations_total"] >= 4

    html_text = (rep_dir / "sql_analytics_report.html").read_text(encoding="utf-8")
    assert "FAIL" in html_text
    assert "0 fallos" not in html_text


def test_sql_pipeline_tie_breakers(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    pd.DataFrame([
        {"customer_id": 1, "customer_name": "C1", "segment": "SMB", "region": "Madrid", "signup_date": "2024-01-01"},
        {"customer_id": 2, "customer_name": "C2", "segment": "SMB", "region": "Madrid", "signup_date": "2024-01-01"},
    ]).to_csv(data_dir / "customers.csv", index=False)
    pd.DataFrame([
        {"product_id": 1, "product_name": "P1", "category": "Tech", "unit_price": 100.0, "unit_cost": 50.0},
    ]).to_csv(data_dir / "products.csv", index=False)
    # Two rows with identical updated_at for order_id=10
    pd.DataFrame([
        {"order_id": 10, "customer_id": 1, "order_date": "2024-02-01", "status": "completed", "channel": "Web", "updated_at": "2024-02-01 10:00:00"},
        {"order_id": 10, "customer_id": 1, "order_date": "2024-02-01", "status": "completed", "channel": "Web", "updated_at": "2024-02-01 10:00:00"},
        {"order_id": 11, "customer_id": 2, "order_date": "2024-02-05", "status": "completed", "channel": "Web", "updated_at": "2024-02-05 10:00:00"},
    ]).to_csv(data_dir / "orders.csv", index=False)
    pd.DataFrame([
        {"order_item_id": 1, "order_id": 10, "product_id": 1, "quantity": 1, "unit_price": 100.0, "discount_pct": 0.0},
        {"order_item_id": 2, "order_id": 11, "product_id": 1, "quantity": 1, "unit_price": 100.0, "discount_pct": 0.0},
    ]).to_csv(data_dir / "order_items.csv", index=False)

    metrics = run_pipeline(
        data_dir=data_dir,
        output_dir=tmp_path / "out",
        figures_dir=tmp_path / "fig",
        reports_dir=tmp_path / "rep",
    )
    assert metrics["summary"]["clean_orders_count"] == 2
    assert metrics["summary"]["total_revenue_eur"] == 200.0
