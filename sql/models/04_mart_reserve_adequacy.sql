-- Booked vs modelled vs actual reserves at the current valuation (paid basis, so every
-- reserve is "future payments"). One row per level x line x company (grcode NULL = industry).
-- booked_reserve     = company's own incurred (case + IBNR) - paid, as filed at the valuation
-- hindsight_reserve  = booked ultimate re-estimated at lag 10 (incurred incl. IBNR, so it covers
--                      the tail) - paid at the valuation. booked - hindsight = reserve run-off
--                      (positive = redundant / favourable, negative = deficient / adverse)
-- actual_reserve     = paid that actually emerged up to lag 10 (no tail; what models target)
CREATE OR REPLACE VIEW mart_reserve_adequacy AS
WITH current_val AS (
    SELECT MAX(valuation_year) AS v FROM model_reserve_results
),
models AS (
    SELECT level, lob, grcode,
           SUM(premium)       FILTER (WHERE method = 'chain_ladder') AS earned_prem_net,
           SUM(latest)        FILTER (WHERE method = 'chain_ladder') AS paid_to_date,
           SUM(ibnr)          FILTER (WHERE method = 'chain_ladder') AS cl_reserve,
           SUM(ibnr)          FILTER (WHERE method = 'bornhuetter_ferguson') AS bf_reserve,
           SUM(ibnr)          FILTER (WHERE method = 'cape_cod')     AS cc_reserve,
           SUM(actual_reserve) FILTER (WHERE method = 'chain_ladder') AS actual_reserve
    FROM mart_backtest
    WHERE value_type = 'paid' AND valuation_year = (SELECT v FROM current_val)
    GROUP BY ALL
),
booked_company AS (
    SELECT lob, grcode,
           SUM(booked_ultimate_at_valuation - paid_at_valuation) AS booked_reserve,
           SUM(booked_ultimate_at_lag10 - paid_at_valuation)     AS hindsight_reserve
    FROM mart_accident_year_summary GROUP BY ALL
),
booked AS (
    SELECT 'company' AS level, lob, grcode, booked_reserve, hindsight_reserve FROM booked_company
    UNION ALL
    SELECT 'industry', b.lob, NULL, SUM(b.booked_reserve), SUM(b.hindsight_reserve)
    FROM booked_company b
    JOIN (SELECT DISTINCT lob, grcode FROM model_reserve_results WHERE level = 'company') e USING (lob, grcode)
    GROUP BY ALL
)
SELECT
    m.level, m.lob, d.lob_name, m.grcode, c.company_name,
    m.earned_prem_net, m.paid_to_date, b.booked_reserve,
    m.cl_reserve, m.bf_reserve, m.cc_reserve, m.actual_reserve, b.hindsight_reserve,
    b.booked_reserve - b.hindsight_reserve                                AS reserve_runoff,
    (b.booked_reserve - b.hindsight_reserve) / NULLIF(b.booked_reserve, 0) AS reserve_runoff_pct,
    (m.paid_to_date + b.booked_reserve)    / NULLIF(m.earned_prem_net, 0) AS booked_ulr,
    (m.paid_to_date + b.hindsight_reserve) / NULLIF(m.earned_prem_net, 0) AS hindsight_ulr,
    (m.paid_to_date + m.cl_reserve)        / NULLIF(m.earned_prem_net, 0) AS cl_ulr,
    (m.paid_to_date + m.bf_reserve)        / NULLIF(m.earned_prem_net, 0) AS bf_ulr,
    (m.paid_to_date + m.cc_reserve)        / NULLIF(m.earned_prem_net, 0) AS cc_ulr,
    b.booked_reserve / NULLIF(m.earned_prem_net, 0)                    AS reserve_to_premium
FROM models m
JOIN booked b ON b.level = m.level AND b.lob = m.lob AND b.grcode IS NOT DISTINCT FROM m.grcode
JOIN dim_line_of_business d ON d.lob = m.lob
LEFT JOIN dim_company c ON c.lob = m.lob AND c.grcode = m.grcode;
