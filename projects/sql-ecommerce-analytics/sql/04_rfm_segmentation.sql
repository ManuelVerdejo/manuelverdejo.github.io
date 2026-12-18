-- 04_rfm_segmentation.sql
-- RFM Customer Segmentation using NTILE(4) window functions.

WITH ref_date AS (
    SELECT MAX(order_date) AS max_date FROM v_clean_orders
),
rfm_base AS (
    SELECT
        f.customer_id,
        CAST(julianday((SELECT max_date FROM ref_date)) - julianday(MAX(f.order_date)) AS INTEGER) AS recency_days,
        COUNT(DISTINCT f.order_id) AS frequency,
        ROUND(SUM(f.line_revenue), 2) AS monetary_eur
    FROM v_fact_order_items f
    GROUP BY f.customer_id
),
rfm_scores AS (
    SELECT
        customer_id,
        recency_days,
        frequency,
        monetary_eur,
        NTILE(4) OVER (ORDER BY recency_days DESC, customer_id ASC) AS r_score,
        NTILE(4) OVER (ORDER BY frequency ASC, customer_id ASC) AS f_score,
        NTILE(4) OVER (ORDER BY monetary_eur ASC, customer_id ASC) AS m_score
    FROM rfm_base
),
rfm_labeled AS (
    SELECT
        *,
        CASE
            WHEN r_score >= 3 AND f_score >= 3 AND m_score >= 3 THEN 'Champions'
            WHEN r_score >= 3 AND f_score >= 2 THEN 'Loyal'
            WHEN r_score >= 3 AND f_score = 1 THEN 'Potential Loyalist'
            WHEN r_score = 2 AND (f_score >= 2 OR m_score >= 3) THEN 'At Risk'
            ELSE 'Hibernating'
        END AS rfm_segment
    FROM rfm_scores
)
SELECT
    rfm_segment,
    COUNT(*) AS customers_count,
    ROUND(AVG(recency_days), 1) AS avg_recency_days,
    ROUND(AVG(frequency), 2) AS avg_frequency,
    ROUND(SUM(monetary_eur), 2) AS total_revenue_eur,
    ROUND(SUM(monetary_eur) * 100.0 / NULLIF(SUM(SUM(monetary_eur)) OVER (), 0), 2) AS revenue_share_pct
FROM rfm_labeled
GROUP BY rfm_segment
ORDER BY total_revenue_eur DESC;
