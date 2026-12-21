-- Staging: deduplicate raw order snapshots keeping latest updated_at deterministically.
WITH ranked_orders AS (
    SELECT
        CAST(order_id AS INTEGER) AS order_id,
        CAST(customer_id AS INTEGER) AS customer_id,
        order_date,
        SUBSTR(order_date, 1, 7) AS order_month,
        UPPER(TRIM(currency)) AS currency,
        CAST(gross_amount AS REAL) AS gross_amount_local,
        CAST(net_amount AS REAL) AS net_amount_local,
        CAST(cogs_amount AS REAL) AS cogs_amount_local,
        CAST(discount_pct AS REAL) AS discount_pct,
        LOWER(TRIM(status)) AS status,
        updated_at,
        ROW_NUMBER() OVER (
            PARTITION BY order_id
            ORDER BY updated_at DESC, status ASC
        ) AS rn
    FROM {{ source('raw', 'raw_orders') }}
)
SELECT
    order_id,
    customer_id,
    order_date,
    order_month,
    currency,
    gross_amount_local,
    net_amount_local,
    cogs_amount_local,
    discount_pct,
    status,
    updated_at
FROM ranked_orders
WHERE rn = 1
