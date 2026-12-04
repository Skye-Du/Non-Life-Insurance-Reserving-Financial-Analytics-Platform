-- Reinsurance (premium side) per company and accident year. Schedule P losses are net of
-- reinsurance only, so cessions are measured on earned premium.
CREATE OR REPLACE TABLE mart_reinsurance AS
SELECT
    lob, grcode, accident_year,
    earned_prem_direct, earned_prem_ceded, earned_prem_net,
    earned_prem_ceded / NULLIF(earned_prem_direct, 0)       AS cession_rate,
    earned_prem_net   / NULLIF(earned_prem_direct, 0)       AS retention_rate,
    earned_prem_ceded < 0                                   AS dq_negative_ceded,
    ABS(earned_prem_direct - earned_prem_ceded - earned_prem_net) > 1 AS dq_premium_not_additive
FROM fact_loss_development
WHERE development_lag = 1;   -- premium is repeated on every lag
