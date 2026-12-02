-- Compare each method's projected ultimate with the actual value at development lag 10
-- (the lower triangle hidden from the models). Chain ladder has no tail factor, so lag 10
-- is the consistent comparison point.
CREATE OR REPLACE VIEW mart_backtest AS
WITH actual_company AS (
    SELECT lob, grcode, accident_year,
           paid_at_lag10 AS actual_paid, incurred_at_lag10 AS actual_incurred
    FROM mart_accident_year_summary
),
actual_industry AS (   -- same eligible companies as the industry model
    SELECT a.lob, a.accident_year,
           SUM(a.actual_paid) AS actual_paid, SUM(a.actual_incurred) AS actual_incurred
    FROM actual_company a
    JOIN (SELECT DISTINCT lob, grcode FROM model_reserve_results WHERE level = 'company') e USING (lob, grcode)
    GROUP BY ALL
),
actual AS (
    SELECT 'company' AS level, lob, grcode, accident_year, actual_paid, actual_incurred FROM actual_company
    UNION ALL
    SELECT 'industry', lob, NULL, accident_year, actual_paid, actual_incurred FROM actual_industry
)
SELECT
    r.*,
    CASE r.value_type WHEN 'paid' THEN a.actual_paid ELSE a.actual_incurred END AS actual_ultimate,
    actual_ultimate - r.latest                         AS actual_reserve,
    r.ultimate - actual_ultimate                       AS prediction_error,
    prediction_error / NULLIF(actual_ultimate, 0)      AS pct_error
FROM model_reserve_results r
JOIN actual a
  ON a.level = r.level AND a.lob = r.lob AND a.accident_year = r.accident_year
 AND a.grcode IS NOT DISTINCT FROM r.grcode;
