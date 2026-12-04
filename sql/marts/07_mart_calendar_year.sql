-- Calendar-year (financial statement) view per company, built from the accident-year triangle.
-- Booked reserve = incurred (case + bulk/IBNR) - paid. Only accident years 1998+ are in the data,
-- so early calendar years understate prior-year activity (calendar year 1998 has none).
CREATE OR REPLACE TABLE mart_calendar_year AS
WITH cells AS (
    SELECT lob, grcode, accident_year, calendar_year, incurred_loss, cum_paid_loss,
           incurred_loss - LAG(incurred_loss, 1, 0) OVER w AS incurred_in_year,
           cum_paid_loss - LAG(cum_paid_loss, 1, 0) OVER w AS paid_in_year
    FROM fact_loss_development
    WHERE is_observed
    WINDOW w AS (PARTITION BY lob, grcode, accident_year ORDER BY development_lag)
)
SELECT
    c.lob, c.grcode, c.calendar_year,
    ANY_VALUE(p.earned_prem_net)                                        AS earned_prem_net,
    SUM(paid_in_year)                                                   AS paid_in_year,
    SUM(incurred_in_year)                                               AS incurred_in_year,
    SUM(incurred_in_year) FILTER (WHERE c.accident_year = c.calendar_year) AS current_ay_incurred,
    -- Prior-year development: change in incurred on earlier accident years.
    -- Positive = adverse (reserves strengthened), negative = favourable (released).
    COALESCE(SUM(incurred_in_year) FILTER (WHERE c.accident_year < c.calendar_year), 0) AS prior_year_development,
    SUM(incurred_loss - cum_paid_loss)                                  AS booked_reserve_end
FROM cells c
LEFT JOIN mart_reinsurance p
  ON p.lob = c.lob AND p.grcode = c.grcode AND p.accident_year = c.calendar_year  -- AY premium ~ CY earned
GROUP BY ALL;
