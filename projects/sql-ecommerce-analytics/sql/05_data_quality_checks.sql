-- 05_data_quality_checks.sql
-- Automated Data Quality Assertions on cleaned analytical views.
-- Every violation_count MUST equal 0 in a healthy pipeline.

SELECT 'duplicate_clean_order_ids' AS check_name, COUNT(*) AS violation_count
FROM (
    SELECT order_id
    FROM v_clean_orders
    GROUP BY order_id
    HAVING COUNT(*) > 1
)
UNION ALL
SELECT 'null_or_blank_clean_regions' AS check_name, COUNT(*) AS violation_count
FROM v_clean_customers
WHERE region IS NULL OR TRIM(region) = ''
UNION ALL
SELECT 'non_positive_fact_line_revenue' AS check_name, COUNT(*) AS violation_count
FROM v_fact_order_items
WHERE line_revenue <= 0 OR quantity <= 0
UNION ALL
SELECT 'orphan_fact_customers' AS check_name, COUNT(*) AS violation_count
FROM v_fact_order_items f
LEFT JOIN v_clean_customers c ON f.customer_id = c.customer_id
WHERE c.customer_id IS NULL
UNION ALL
SELECT 'orphan_fact_products' AS check_name, COUNT(*) AS violation_count
FROM v_fact_order_items f
LEFT JOIN raw_products p ON f.product_id = p.product_id
WHERE p.product_id IS NULL;
