-- Grain: lob x company x accident year x development lag (full 10x10 square).
CREATE OR REPLACE TABLE fact_loss_development AS
SELECT
    lob, grcode, accident_year, development_lag, calendar_year, is_observed,
    cum_paid_loss, incr_paid_loss, reported_incurred, case_reserve, bulk_ibnr, incurred_loss,
    earned_prem_direct, earned_prem_ceded, earned_prem_net
FROM stg_schedule_p;
