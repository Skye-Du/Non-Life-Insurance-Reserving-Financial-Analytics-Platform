-- Backtest: compare each method's projection with what actually emerged.
--
-- At valuation year V the triangle covers accident years first_ay..V and development lags
-- 1..(V - first_ay + 1). With no tail factor, every method projects to that last lag (the
-- "horizon"), so the like-for-like actual is the cumulative value at the horizon lag, read from
-- the full 10x10 square (cells after V were hidden from the models).
CREATE OR REPLACE VIEW mart_backtest AS
WITH first_ay AS (
    SELECT MIN(accident_year) AS y FROM fact_loss_development
),
valuations AS (
    SELECT DISTINCT valuation_year, valuation_year - (SELECT y FROM first_ay) + 1 AS horizon_lag
    FROM model_reserve_results
),
actual_company AS (
    SELECT v.valuation_year, v.horizon_lag, f.lob, f.grcode, f.accident_year,
           f.cum_paid_loss AS actual_paid, f.reported_incurred AS actual_incurred
    FROM valuations v
    JOIN fact_loss_development f
      ON f.development_lag = v.horizon_lag AND f.accident_year <= v.valuation_year
),
eligible AS (
    SELECT DISTINCT lob, grcode FROM model_reserve_results WHERE level = 'company'
),
actual AS (
    SELECT 'company' AS level, a.* FROM actual_company a JOIN eligible USING (lob, grcode)
    UNION ALL
    SELECT 'industry', valuation_year, horizon_lag, lob, NULL, accident_year,
           SUM(actual_paid), SUM(actual_incurred)
    FROM actual_company JOIN eligible USING (lob, grcode)
    GROUP BY ALL
)
SELECT
    r.*,
    a.horizon_lag,
    CASE r.value_type WHEN 'paid' THEN a.actual_paid ELSE a.actual_incurred END AS actual_ultimate,
    actual_ultimate - r.latest                      AS actual_reserve,
    r.ultimate - actual_ultimate                    AS prediction_error,
    prediction_error / NULLIF(actual_ultimate, 0)   AS pct_error,
    CASE WHEN r.reserve_p05 IS NOT NULL
         THEN actual_reserve BETWEEN r.reserve_p05 AND r.reserve_p95 END AS in_mack_90_interval
FROM model_reserve_results r
JOIN actual a
  ON a.level = r.level AND a.valuation_year = r.valuation_year AND a.lob = r.lob
 AND a.accident_year = r.accident_year AND a.grcode IS NOT DISTINCT FROM r.grcode;
