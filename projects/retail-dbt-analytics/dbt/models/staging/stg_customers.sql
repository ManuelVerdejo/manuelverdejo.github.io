-- Staging: normalize customer emails, acquisition channel casing, and null countries.
SELECT
    CAST(customer_id AS INTEGER) AS customer_id,
    LOWER(TRIM(email)) AS email,
    signup_date,
    SUBSTR(signup_date, 1, 7) AS signup_month,
    CASE LOWER(TRIM(acquisition_channel))
        WHEN 'organic' THEN 'Organic'
        WHEN 'paid search' THEN 'Paid Search'
        WHEN 'linkedin' THEN 'LinkedIn'
        WHEN 'referral' THEN 'Referral'
        WHEN 'partner' THEN 'Partner'
        ELSE 'Other'
    END AS acquisition_channel,
    COALESCE(NULLIF(TRIM(country), ''), 'Unknown') AS country,
    TRIM(plan_tier) AS plan_tier,
    UPPER(TRIM(default_currency)) AS default_currency
FROM {{ source('raw', 'raw_customers') }}
WHERE customer_id IS NOT NULL
