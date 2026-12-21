-- Mart: monthly revenue (EUR), gross profit, margin %, active/churned subscribers, MoM % & 3M rolling avg.
WITH monthly_rev AS (
    SELECT
        order_month AS report_month,
        COUNT(DISTINCT order_id) AS orders_count,
        COUNT(DISTINCT customer_id) AS paying_customers,
        ROUND(SUM(net_amount_eur), 2) AS net_revenue_eur,
        ROUND(SUM(gross_profit_eur), 2) AS gross_profit_eur,
        ROUND(100.0 * SUM(gross_profit_eur) / NULLIF(SUM(net_amount_eur), 0), 2) AS gross_margin_pct
    FROM {{ ref('int_orders_enriched') }}
    GROUP BY order_month
),
monthly_subs AS (
    SELECT
        billing_month AS report_month,
        COUNT(DISTINCT customer_id) AS total_subscribers,
        SUM(CASE WHEN status = 'churned' THEN 1 ELSE 0 END) AS churned_subscribers,
        ROUND(100.0 * SUM(CASE WHEN status = 'churned' THEN 1 ELSE 0 END) / NULLIF(COUNT(DISTINCT customer_id), 0), 2) AS monthly_churn_pct
    FROM {{ ref('stg_subscriptions') }}
    GROUP BY billing_month
)
SELECT
    r.report_month,
    r.orders_count,
    r.paying_customers,
    r.net_revenue_eur,
    r.gross_profit_eur,
    r.gross_margin_pct,
    COALESCE(s.total_subscribers, r.paying_customers) AS total_subscribers,
    COALESCE(s.churned_subscribers, 0) AS churned_subscribers,
    COALESCE(s.monthly_churn_pct, 0.0) AS monthly_churn_pct,
    ROUND(
        AVG(r.net_revenue_eur) OVER (
            ORDER BY r.report_month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ),
        2
    ) AS rolling_3m_rev_eur,
    ROUND(
        100.0 * (r.net_revenue_eur - LAG(r.net_revenue_eur) OVER (ORDER BY r.report_month))
        / NULLIF(LAG(r.net_revenue_eur) OVER (ORDER BY r.report_month), 0),
        2
    ) AS mom_growth_pct
FROM monthly_rev r
LEFT JOIN monthly_subs s
    ON r.report_month = s.report_month
ORDER BY r.report_month
