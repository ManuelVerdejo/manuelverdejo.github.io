-- 01_clean_views.sql
-- Staging & Star Schema Cleaning Layer:
-- 1. Deduplicates raw orders keeping the most recent updated_at per order_id.
-- 2. Normalizes missing customer regions via COALESCE.
-- 3. Filters completed orders and valid positive line items into v_fact_order_items.

DROP VIEW IF EXISTS v_fact_order_items;
DROP VIEW IF EXISTS v_clean_orders;
DROP VIEW IF EXISTS v_clean_customers;

CREATE VIEW v_clean_customers AS
SELECT
    customer_id,
    customer_name,
    COALESCE(NULLIF(TRIM(segment), ''), 'Consumer') AS segment,
    COALESCE(NULLIF(TRIM(region), ''), 'Sin Asignar') AS region,
    signup_date
FROM raw_customers;

CREATE VIEW v_clean_orders AS
WITH ranked_orders AS (
    SELECT
        order_id,
        customer_id,
        order_date,
        LOWER(TRIM(status)) AS status,
        channel,
        updated_at,
        ROW_NUMBER() OVER (
            PARTITION BY order_id
            ORDER BY updated_at DESC, rowid DESC
        ) AS rn
    FROM raw_orders
)
SELECT
    order_id,
    customer_id,
    order_date,
    strftime('%Y-%m', order_date) AS order_month,
    strftime('%Y', order_date) AS order_year,
    status,
    channel,
    updated_at
FROM ranked_orders
WHERE rn = 1
  AND status = 'completed';

CREATE VIEW v_fact_order_items AS
SELECT
    oi.order_item_id,
    o.order_id,
    o.customer_id,
    c.region,
    c.segment,
    o.order_date,
    o.order_month,
    o.order_year,
    o.channel,
    oi.product_id,
    p.product_name,
    p.category,
    oi.quantity,
    oi.unit_price,
    ROUND(oi.quantity * oi.unit_price, 2) AS line_revenue,
    ROUND(oi.quantity * p.unit_cost, 2) AS line_cost,
    ROUND((oi.quantity * oi.unit_price) - (oi.quantity * p.unit_cost), 2) AS line_margin
FROM raw_order_items oi
INNER JOIN v_clean_orders o
    ON oi.order_id = o.order_id
INNER JOIN v_clean_customers c
    ON o.customer_id = c.customer_id
INNER JOIN raw_products p
    ON oi.product_id = p.product_id
WHERE oi.quantity > 0
  AND oi.unit_price > 0;
