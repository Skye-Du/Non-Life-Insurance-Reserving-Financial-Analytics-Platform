-- Industry view: all companies combined, by line of business and accident year.
CREATE OR REPLACE VIEW mart_lob_summary AS
SELECT
    s.lob, d.lob_name, s.accident_year,
    COUNT(*)                         AS n_companies,
    SUM(earned_prem_net)             AS earned_prem_net,
    SUM(paid_at_valuation)           AS paid_at_valuation,
    SUM(incurred_at_valuation)       AS incurred_at_valuation,
    SUM(paid_at_lag10)               AS paid_at_lag10,
    SUM(paid_at_valuation) / NULLIF(SUM(earned_prem_net), 0) AS paid_lr_at_valuation,
    SUM(paid_at_lag10)     / NULLIF(SUM(earned_prem_net), 0) AS paid_lr_at_lag10
FROM mart_accident_year_summary s
JOIN dim_line_of_business d USING (lob)
GROUP BY ALL
ORDER BY s.lob, s.accident_year;
