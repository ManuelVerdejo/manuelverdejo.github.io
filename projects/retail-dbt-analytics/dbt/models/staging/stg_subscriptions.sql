-- Staging: standardize monthly subscription states.
SELECT
    CAST(subscription_id AS INTEGER) AS subscription_id,
    CAST(customer_id AS INTEGER) AS customer_id,
    TRIM(billing_month) AS billing_month,
    TRIM(plan_tier) AS plan_tier,
    LOWER(TRIM(status)) AS status
FROM {{ source('raw', 'raw_subscriptions') }}
WHERE subscription_id IS NOT NULL
