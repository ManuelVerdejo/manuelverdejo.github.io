"""Automated pytest suite for retail-dbt-analytics."""

import sys
from pathlib import Path
import pandas as pd
import yaml

PROJ_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))

from generate_raw_data import generate_raw_datasets  # noqa: E402
from run_pipeline import run_pipeline  # noqa: E402


def test_dbt_yaml_configs_and_jinja_macros():
    for rel in ("dbt/dbt_project.yml", "dbt/models/sources.yml", "dbt/models/schema.yml"):
        data = yaml.safe_load((PROJ_DIR / rel).read_text(encoding="utf-8"))
        assert isinstance(data, dict)
    schema = yaml.safe_load((PROJ_DIR / "dbt/models/schema.yml").read_text(encoding="utf-8"))
    model_names = {m["name"] for m in schema["models"]}
    assert {
        "stg_customers",
        "stg_orders",
        "int_orders_enriched",
        "mart_monthly_revenue_churn",
        "mart_channel_unit_economics",
        "mart_plan_tier_economics",
    }.issubset(model_names)

    for stg in (PROJ_DIR / "dbt/models/staging").glob("*.sql"):
        assert "{{ source(" in stg.read_text(encoding="utf-8"), f"Missing source() in {stg.name}"
    for rel in (
        "dbt/models/intermediate/int_orders_enriched.sql",
        "dbt/models/marts/mart_monthly_revenue_churn.sql",
        "dbt/models/marts/mart_channel_unit_economics.sql",
        "dbt/models/marts/mart_plan_tier_economics.sql",
        "dbt/tests/assert_positive_net_revenue.sql",
        "dbt/tests/assert_no_orphan_orders.sql",
    ):
        assert "{{ ref(" in (PROJ_DIR / rel).read_text(encoding="utf-8"), f"Missing ref() in {rel}"


def test_pipeline_end_to_end(tmp_path):
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "output"
    fig_dir = tmp_path / "figures"
    demo_path = tmp_path / "demo.html"

    generate_raw_datasets(raw_dir=raw_dir, seed=42, use_live_fx=False)
    metrics = run_pipeline(raw_dir=raw_dir, output_dir=out_dir, figures_dir=fig_dir, demo_path=demo_path)

    assert metrics["summary"]["dq_violations_total"] == 0
    assert metrics["summary"]["dq_passed"] == 8
    assert metrics["summary"]["deduped_orders"] > 0
    assert len(metrics["monthly_kpis"]) == 24
    assert len(metrics["channel_unit_economics"]) == 5
    for ch in metrics["channel_unit_economics"]:
        assert ch["ltv_to_cac_ratio"] > 0
        assert ch["cac_eur"] > 0

    tiers = metrics["plan_tier_economics"]
    assert len(tiers) == 3
    assert abs(sum(t["revenue_share_pct"] for t in tiers) - 100.0) < 0.2

    for artifact in (
        out_dir / "pipeline_metrics.json",
        out_dir / "mart_monthly_revenue_churn.csv",
        out_dir / "mart_channel_unit_economics.csv",
        out_dir / "mart_plan_tier_economics.csv",
        fig_dir / "mrr_margin_trend.svg",
        fig_dir / "channel_ltv_cac.svg",
        fig_dir / "dq_lineage_summary.svg",
        demo_path,
    ):
        assert artifact.exists() and artifact.stat().st_size > 200


def test_pipeline_catches_injected_orphan_order(tmp_path):
    raw_dir = tmp_path / "raw"
    generate_raw_datasets(raw_dir=raw_dir, seed=42, use_live_fx=False)
    orders_path = raw_dir / "raw_orders.csv"
    df = pd.read_csv(orders_path)
    bad = pd.DataFrame([{
        "order_id": 999999,
        "customer_id": 888888,
        "order_date": "2025-10-01",
        "currency": "EUR",
        "gross_amount": 50.0,
        "net_amount": 50.0,
        "cogs_amount": 10.0,
        "discount_pct": 0.0,
        "status": "completed",
        "updated_at": "2025-10-01 12:00:00",
    }])
    pd.concat([df, bad], ignore_index=True).to_csv(orders_path, index=False)

    metrics = run_pipeline(
        raw_dir=raw_dir,
        output_dir=tmp_path / "out",
        figures_dir=tmp_path / "fig",
        demo_path=tmp_path / "demo.html",
    )
    orphan_check = next(d for d in metrics["data_quality"] if d["id"] == "no_orphan_orders")
    assert orphan_check["violation_count"] == 1
