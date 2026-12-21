-- Intermediate: filter valid completed orders, convert amounts to EUR, and compute gross margin.
SELECT
    o.order_id,
    o.customer_id,
    c.acquisition_channel,
    c.country,
    c.plan_tier,
    o.order_date,
    o.order_month,
    o.currency,
    ROUND(o.gross_amount_local * COALESCE(fx.eur_per_unit, 1.0), 2) AS gross_amount_eur,
    ROUND(o.net_amount_local * COALESCE(fx.eur_per_unit, 1.0), 2) AS net_amount_eur,
    ROUND(o.cogs_amount_local * COALESCE(fx.eur_per_unit, 1.0), 2) AS cogs_amount_eur,
    ROUND((o.net_amount_local - o.cogs_amount_local) * COALESCE(fx.eur_per_unit, 1.0), 2) AS gross_profit_eur,
    o.discount_pct
FROM {{ ref('stg_orders') }} o
INNER JOIN {{ ref('stg_customers') }} c
    ON o.customer_id = c.customer_id
LEFT JOIN {{ ref('stg_fx_rates') }} fx
    ON o.order_month = fx.fx_month
   AND o.currency = fx.currency
WHERE o.status = 'completed'
  AND o.net_amount_local > 0
