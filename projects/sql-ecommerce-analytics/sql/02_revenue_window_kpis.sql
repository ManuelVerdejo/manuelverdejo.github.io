-- 02_revenue_window_kpis.sql
-- Monthly revenue KPIs using Window Functions:
-- MoM Growth (LAG), Cumulative YTD Revenue, and 3-Month Rolling Average.

WITH monthly_agg AS (
    SELECT
        order_month,
        order_year,
        COUNT(DISTINCT order_id) AS orders_count,
        COUNT(DISTINCT customer_id) AS active_customers,
        ROUND(SUM(line_revenue), 2) AS revenue_eur,
        ROUND(SUM(line_margin), 2) AS margin_eur
    FROM v_fact_order_items
    GROUP BY order_month, order_year
)
SELECT
    order_month,
    order_year,
    orders_count,
    active_customers,
    revenue_eur,
    margin_eur,
    ROUND(revenue_eur / NULLIF(orders_count, 0), 2) AS aov_eur,
    ROUND(
        (revenue_eur - LAG(revenue_eur) OVER (ORDER BY order_month)) * 100.0
        / NULLIF(LAG(revenue_eur) OVER (ORDER BY order_month), 0),
        2
    ) AS mom_growth_pct,
    ROUND(
        SUM(revenue_eur) OVER (
            PARTITION BY order_year
            ORDER BY order_month
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ),
        2
    ) AS ytd_revenue_eur,
    ROUND(
        AVG(revenue_eur) OVER (
            ORDER BY order_month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ),
        2
    ) AS rolling_3m_avg_eur
FROM monthly_agg
ORDER BY order_month;
