-- Singular dbt test: every enriched order must carry strictly positive EUR net revenue.
SELECT
    order_id,
    net_amount_eur
FROM int_orders_enriched
WHERE net_amount_eur <= 0
