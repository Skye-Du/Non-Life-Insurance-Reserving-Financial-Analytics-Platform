-- Mack interval calibration: how often did the actual total reserve of a triangle fall inside
-- Mack's 90% interval (5th-95th lognormal percentiles)? Well calibrated -> about 90%.
CREATE OR REPLACE VIEW mart_mack_coverage AS
WITH actual_totals AS (
    SELECT valuation_year, level, lob, grcode, value_type, SUM(actual_reserve) AS actual_reserve
    FROM mart_backtest WHERE method = 'mack'
    GROUP BY ALL
),
joined AS (
    SELECT t.*, a.actual_reserve,
           a.actual_reserve BETWEEN t.reserve_p05 AND t.reserve_p95 AS inside,
           a.actual_reserve > t.reserve_p95                         AS above
    FROM model_mack_totals t
    JOIN actual_totals a
      ON a.valuation_year = t.valuation_year AND a.level = t.level AND a.lob = t.lob
     AND a.value_type = t.value_type AND a.grcode IS NOT DISTINCT FROM t.grcode
    WHERE t.reserve_p05 IS NOT NULL
)
SELECT j.valuation_year, j.level, j.lob, d.lob_name, j.value_type,
       COUNT(*)                                   AS n_triangles,
       AVG(CASE WHEN inside THEN 1.0 ELSE 0 END)  AS coverage_90,
       AVG(CASE WHEN above THEN 1.0 ELSE 0 END)   AS share_above_p95
FROM joined j JOIN dim_line_of_business d USING (lob)
GROUP BY ALL;
