-- Incremental paid by accident year x development year: feeds the triangles.
CREATE OR REPLACE TABLE mart_claims_development AS
SELECT
    line_of_business,
    accident_year,
    MAKE_DATE(CAST(accident_year + development_year - 1 AS INTEGER), 12, 31) AS development_year_end,
    development_year,
    SUM(paid_amount) AS paid_amount
FROM stg_claims
GROUP BY ALL;
