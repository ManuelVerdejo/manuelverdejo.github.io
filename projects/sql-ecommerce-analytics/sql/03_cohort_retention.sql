-- 03_cohort_retention.sql
-- Monthly customer acquisition cohort retention (months 0 to 6).

WITH valid_orders AS (
    SELECT DISTINCT
        order_id,
        customer_id,
        order_date,
        order_month
    FROM v_fact_order_items
),
customer_first_month AS (
    SELECT
        customer_id,
        MIN(order_month) AS cohort_month
    FROM valid_orders
    GROUP BY customer_id
),
eligible_cohorts AS (
    SELECT
        customer_id,
        cohort_month
    FROM customer_first_month
    WHERE cohort_month <= strftime(
        '%Y-%m',
        date((SELECT MAX(order_date) FROM valid_orders), '-6 months')
    )
),
eligible_total AS (
    SELECT COUNT(*) AS total_eligible_customers
    FROM eligible_cohorts
),
customer_activity AS (
    SELECT DISTINCT
        o.customer_id,
        ec.cohort_month,
        ((CAST(strftime('%Y', o.order_date) AS INTEGER) - CAST(substr(ec.cohort_month, 1, 4) AS INTEGER)) * 12)
        + (CAST(strftime('%m', o.order_date) AS INTEGER) - CAST(substr(ec.cohort_month, 6, 2) AS INTEGER)) AS month_index
    FROM valid_orders o
    INNER JOIN eligible_cohorts ec
        ON o.customer_id = ec.customer_id
)
SELECT
    ca.month_index,
    COUNT(DISTINCT ca.customer_id) AS retained_customers,
    (SELECT total_eligible_customers FROM eligible_total) AS eligible_customers,
    ROUND(
        COUNT(DISTINCT ca.customer_id) * 100.0 / NULLIF((SELECT total_eligible_customers FROM eligible_total), 0),
        2
    ) AS avg_retention_pct
FROM customer_activity ca
WHERE ca.month_index BETWEEN 0 AND 6
GROUP BY ca.month_index
ORDER BY ca.month_index;
