-- Mart: plan tier economics (Starter, Growth, Scale) with revenue share, gross margin, ARPU & churn.
WITH tier_rev AS (
    SELECT
        plan_tier,
        COUNT(DISTINCT customer_id) AS customers_count,
        COUNT(DISTINCT order_id) AS orders_count,
        ROUND(SUM(net_amount_eur), 2) AS net_revenue_eur,
        ROUND(SUM(gross_profit_eur), 2) AS gross_profit_eur,
        ROUND(100.0 * SUM(gross_profit_eur) / NULLIF(SUM(net_amount_eur), 0), 2) AS gross_margin_pct,
        ROUND(SUM(net_amount_eur) / NULLIF(COUNT(DISTINCT order_id), 0), 2) AS arpu_eur
    FROM {{ ref('int_orders_enriched') }}
    GROUP BY plan_tier
),
tier_churn AS (
    SELECT
        plan_tier,
        ROUND(
            100.0 * SUM(CASE WHEN status = 'churned' THEN 1 ELSE 0 END)
            / NULLIF(COUNT(subscription_id), 0),
            2
        ) AS monthly_churn_pct
    FROM {{ ref('stg_subscriptions') }}
    GROUP BY plan_tier
),
total_rev AS (
    SELECT SUM(net_revenue_eur) AS total_eur FROM tier_rev
)
SELECT
    r.plan_tier,
    r.customers_count,
    r.orders_count,
    r.net_revenue_eur,
    ROUND(100.0 * r.net_revenue_eur / NULLIF(t.total_eur, 0), 2) AS revenue_share_pct,
    r.gross_profit_eur,
    r.gross_margin_pct,
    r.arpu_eur,
    COALESCE(c.monthly_churn_pct, 0.0) AS monthly_churn_pct
FROM tier_rev r
CROSS JOIN total_rev t
LEFT JOIN tier_churn c
    ON r.plan_tier = c.plan_tier
ORDER BY r.net_revenue_eur DESC
