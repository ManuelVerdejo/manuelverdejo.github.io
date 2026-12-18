# SQL & Analytics Engineering — E-Commerce Revenue, Cohorts & RFM

End-to-end relational SQL analytics pipeline built with **SQLite**, **Window Functions** (`ROW_NUMBER`, `LAG`, `NTILE`, `SUM/AVG OVER`), **CTE cohort retention modeling**, **RFM customer segmentation**, and **automated SQL data quality assertions**.

## Business Problem & Engineering Architecture
Raw operational exports rarely arrive clean: this project simulates a realistic multi-table e-commerce database (`customers`, `products`, `orders`, `order_items`) containing duplicate order snapshots, missing customer regions, cancelled orders, and negative-quantity test records, then builds a reproducible SQL transformation & reporting layer:

1. [`sql/01_clean_views.sql`](sql/01_clean_views.sql) — Deduplicates orders keeping the latest `updated_at` (with deterministic `rowid` tie-breaker), normalizes null regions with `COALESCE`, and materializes star-schema views (`v_clean_customers`, `v_clean_orders`, `v_fact_order_items`).
2. [`sql/02_revenue_window_kpis.sql`](sql/02_revenue_window_kpis.sql) — Computes monthly revenue, AOV, MoM growth (`LAG`), cumulative YTD revenue, and 3-month rolling average (with the HTML report rendering the last 12 months in the detail table).
3. [`sql/03_cohort_retention.sql`](sql/03_cohort_retention.sql) — Assigns acquisition cohorts dynamically up to 6 months before the latest observed order date and tracks 0–6 month customer retention rates.
4. [`sql/04_rfm_segmentation.sql`](sql/04_rfm_segmentation.sql) — Scores Recency, Frequency, and Monetary value via deterministic `NTILE(4)` window functions into `Champions`, `Loyal`, `Potential Loyalist`, `At Risk`, and `Hibernating`.
5. [`sql/05_data_quality_checks.sql`](sql/05_data_quality_checks.sql) — Automated data quality assertions verifying zero duplicate clean keys, zero null regions, zero raw orphan joins (orders/customers/products), zero pre-signup orders, and zero non-positive line items.

## Visual Results

| Monthly Revenue & 3M Rolling Avg | RFM Segmentation |
| :---: | :---: |
| ![Monthly Revenue](figures/monthly_revenue_trend.svg) | ![RFM Segmentation](figures/rfm_segmentation.svg) |

![Cohort Retention](figures/cohort_retention.svg)

## Interactive Report & Tests
- **Executive HTML Report:** [`reports/sql_analytics_report.html`](reports/sql_analytics_report.html)
- **Automated Tests:** [`tests/test_sql_pipeline.py`](tests/test_sql_pipeline.py)

```bash
pip install -r requirements.txt
python generate_dataset.py
python run_sql_pipeline.py
pytest tests/ -v
```
