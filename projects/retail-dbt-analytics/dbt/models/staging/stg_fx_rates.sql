-- Staging: monthly FX conversion rates to EUR.
SELECT
    TRIM(fx_month) AS fx_month,
    UPPER(TRIM(currency)) AS currency,
    CAST(eur_per_unit AS REAL) AS eur_per_unit
FROM {{ source('raw', 'raw_fx_rates') }}
WHERE eur_per_unit > 0
