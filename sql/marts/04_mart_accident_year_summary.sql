-- Per company & accident year: position at valuation (latest diagonal) vs actual outcome at lag 10.
CREATE OR REPLACE TABLE mart_accident_year_summary AS
WITH latest AS (
    SELECT lob, grcode, accident_year,
           ARG_MAX(cum_paid_loss, development_lag)     AS paid_at_valuation,
           ARG_MAX(reported_incurred, development_lag) AS incurred_at_valuation,
           ARG_MAX(incurred_loss, development_lag)     AS booked_ultimate_at_valuation,
           MAX(development_lag)                        AS lag_at_valuation
    FROM fact_loss_development
    WHERE is_observed
    GROUP BY ALL
),
final AS (
    SELECT lob, grcode, accident_year, earned_prem_net,
           cum_paid_loss     AS paid_at_lag10,
           reported_incurred AS incurred_at_lag10,
           incurred_loss     AS booked_ultimate_at_lag10   -- company's own estimate incl. IBNR
    FROM fact_loss_development
    WHERE development_lag = 10
)
SELECT
    f.lob, f.grcode, f.accident_year, l.lag_at_valuation, f.earned_prem_net,
    l.paid_at_valuation, l.incurred_at_valuation, l.booked_ultimate_at_valuation,
    f.paid_at_lag10, f.incurred_at_lag10, f.booked_ultimate_at_lag10,
    l.paid_at_valuation / NULLIF(f.earned_prem_net, 0)  AS paid_lr_at_valuation,
    f.paid_at_lag10     / NULLIF(f.earned_prem_net, 0)  AS paid_lr_at_lag10
FROM final f
JOIN latest l USING (lob, grcode, accident_year);
