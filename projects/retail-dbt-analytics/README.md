# Retail Analytics Engineering — dbt + DuckDB / SQL

Layered analytics engineering project transforming dirty, multi-currency retail & subscription exports (`EUR`, `USD`, `GBP`) into tested business marts for **Monthly Revenue, Gross Margin, Churn, CAC, LTV, and Payback**.

- **Interactive Demo & SQL Explorer:** [`demo.html`](demo.html)
- **Automated Tests:** [`tests/test_dbt_pipeline.py`](tests/test_dbt_pipeline.py)

## Architecture (`raw -> staging -> intermediate -> marts`)

```text
data/raw/*.csv (+ optional Frankfurter live FX API)
  -> dbt/models/staging/      (stg_customers, stg_orders, stg_subscriptions, stg_fx_rates)
  -> dbt/models/intermediate/ (int_orders_enriched: EUR conversion, COGS & gross profit)
  -> dbt/models/marts/        (mart_monthly_revenue_churn, mart_channel_unit_economics)
  -> dbt/tests/               (singular & schema DQ assertions)
```

## Key Data Quality Rules Handled
- Order snapshot deduplication with `ROW_NUMBER()` keeping latest `updated_at`.
- Normalization of whitespace/casing in emails and acquisition channels (`Organic`, `Paid Search`, `LinkedIn`, `Referral`, `Partner`).
- Null country coalescing (`Unknown`) and exclusion of cancelled or negative test transactions.
- 7 automated SQL assertions (`unique`, `not_null`, `accepted_values`, `assert_positive_net_revenue`, `assert_no_orphan_orders`).

## Visual Results

![Pipeline Lineage & DQ](figures/dq_lineage_summary.svg)

| Monthly Net Revenue & Margin | Channel Unit Economics (LTV:CAC) |
| :---: | :---: |
| ![MRR Margin](figures/mrr_margin_trend.svg) | ![Channel LTV CAC](figures/channel_ltv_cac.svg) |

## Run Locally

```bash
pip install -r requirements.txt
python generate_raw_data.py           # add --live-fx to pull EUR FX rates from Frankfurter API
python run_pipeline.py                # uses DuckDB if installed, otherwise SQLite
pytest tests/ -v
```

For native `dbt` execution with DuckDB or PostgreSQL, copy [`dbt/profiles.yml.example`](dbt/profiles.yml.example) to `~/.dbt/profiles.yml` and run `dbt run && dbt test` inside `dbt/`.
