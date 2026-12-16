"""Automated pytest suite for the SQL & Analytics Engineering pipeline."""

import sys
from pathlib import Path

PROJ_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))

from generate_dataset import generate_datasets  # noqa: E402
from run_sql_pipeline import run_pipeline  # noqa: E402


def test_sql_pipeline_end_to_end():
    generate_datasets(seed=42)
    metrics = run_pipeline()

    # 1. All data quality assertions must report zero violations
    dq = metrics["data_quality"]
    assert len(dq) == 5
    for check in dq:
        assert check["violation_count"] == 0, f"Failed check: {check}"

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
    assert abs(sum(r["revenue_share_pct"] for r in rfm) - 100.0) < 0.1

    # 4. Cohort retention M0 must be 100.0%
    cohorts = metrics["cohort_retention"]
    assert cohorts[0]["month_index"] == 0
    assert cohorts[0]["avg_retention_pct"] == 100.0

    # 5. Visual & HTML artifacts exist and are non-empty
    for rel in [
        "output/metrics.json",
        "figures/monthly_revenue_trend.svg",
        "figures/rfm_segmentation.svg",
        "figures/cohort_retention.svg",
        "reports/sql_analytics_report.html",
    ]:
        p = PROJ_DIR / rel
        assert p.exists() and p.stat().st_size > 200, f"Missing or empty output: {rel}"
