-- One row per valuation x level x line x value type x method.
-- reserve_error_pct     = (sum predicted reserve - sum actual reserve) / sum actual reserve
-- median_abs_error_pct  = median over triangles of |predicted - actual| / |actual| (company level)
CREATE OR REPLACE VIEW mart_backtest_summary AS
WITH by_triangle AS (
    SELECT valuation_year, level, lob, grcode, value_type, method,
           SUM(ibnr) AS predicted_reserve, SUM(actual_reserve) AS actual_reserve
    FROM mart_backtest
    GROUP BY ALL
)
SELECT
    b.valuation_year, b.level, b.lob, d.lob_name, b.value_type, b.method,
    COUNT(*)                     AS n_triangles,
    SUM(predicted_reserve)       AS predicted_reserve,
    SUM(actual_reserve)          AS actual_reserve,
    (SUM(predicted_reserve) - SUM(actual_reserve)) / NULLIF(SUM(actual_reserve), 0) AS reserve_error_pct,
    MEDIAN(ABS(predicted_reserve - actual_reserve) / NULLIF(ABS(actual_reserve), 0)) AS median_abs_error_pct
FROM by_triangle b
JOIN dim_line_of_business d USING (lob)
GROUP BY ALL;
