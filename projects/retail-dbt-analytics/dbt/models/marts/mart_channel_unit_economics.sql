-- Mart: acquisition channel unit economics (CAC, LTV gross profit, LTV:CAC ratio, payback months).
WITH channel_spend AS (
    SELECT
        TRIM(acquisition_channel) AS acquisition_channel,
        ROUND(SUM(CAST(marketing_spend_eur AS REAL)), 2) AS total_spend_eur
    FROM {{ source('raw', 'raw_marketing_spend') }}
    GROUP BY TRIM(acquisition_channel)
),
channel_customers AS (
    SELECT
        acquisition_channel,
        COUNT(DISTINCT customer_id) AS customers_acquired
    FROM {{ ref('stg_customers') }}
    GROUP BY acquisition_channel
),
channel_revenue AS (
    SELECT
        acquisition_channel,
        ROUND(SUM(net_amount_eur), 2) AS total_revenue_eur,
        ROUND(SUM(gross_profit_eur), 2) AS total_gross_profit_eur,
        COUNT(DISTINCT order_id) AS total_orders
    FROM {{ ref('int_orders_enriched') }}
    GROUP BY acquisition_channel
),
channel_churn AS (
    SELECT
        c.acquisition_channel,
        ROUND(
            100.0 * SUM(CASE WHEN s.status = 'churned' THEN 1 ELSE 0 END)
            / NULLIF(COUNT(s.subscription_id), 0),
            2
        ) AS avg_monthly_churn_pct
    FROM {{ ref('stg_subscriptions') }} s
    INNER JOIN {{ ref('stg_customers') }} c
        ON s.customer_id = c.customer_id
    GROUP BY c.acquisition_channel
)
SELECT
    cc.acquisition_channel,
    cc.customers_acquired,
    COALESCE(cs.total_spend_eur, 0.0) AS total_spend_eur,
    COALESCE(cr.total_revenue_eur, 0.0) AS total_revenue_eur,
    COALESCE(cr.total_gross_profit_eur, 0.0) AS total_gross_profit_eur,
    ROUND(COALESCE(cs.total_spend_eur, 0.0) / NULLIF(cc.customers_acquired, 0), 2) AS cac_eur,
    ROUND(
        (COALESCE(cr.total_gross_profit_eur, 0.0) / NULLIF(cr.total_orders, 0))
        / NULLIF(COALESCE(ch.avg_monthly_churn_pct, 4.0) / 100.0, 0),
        2
    ) AS ltv_gross_profit_eur,
    ROUND(
        ((COALESCE(cr.total_gross_profit_eur, 0.0) / NULLIF(cr.total_orders, 0))
        / NULLIF(COALESCE(ch.avg_monthly_churn_pct, 4.0) / 100.0, 0))
        / NULLIF(COALESCE(cs.total_spend_eur, 0.0) / NULLIF(cc.customers_acquired, 0), 0),
        2
    ) AS ltv_to_cac_ratio,
    ROUND(
        (COALESCE(cs.total_spend_eur, 0.0) / NULLIF(cc.customers_acquired, 0))
        / NULLIF(COALESCE(cr.total_gross_profit_eur, 0.0) / NULLIF(cr.total_orders, 0), 0),
        1
    ) AS payback_months,
    COALESCE(ch.avg_monthly_churn_pct, 0.0) AS avg_monthly_churn_pct
FROM channel_customers cc
LEFT JOIN channel_spend cs
    ON cc.acquisition_channel = cs.acquisition_channel
LEFT JOIN channel_revenue cr
    ON cc.acquisition_channel = cr.acquisition_channel
LEFT JOIN channel_churn ch
    ON cc.acquisition_channel = ch.acquisition_channel
ORDER BY ltv_to_cac_ratio DESC
