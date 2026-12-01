-- Paid loss ratio by accident year (placeholder until premium mapping is confirmed).
CREATE OR REPLACE VIEW mart_loss_ratio AS
SELECT
    c.accident_year,
    SUM(c.paid_amount) AS paid_losses
    -- , SUM(p.earned_premium) AS earned_premium
    -- , SUM(c.paid_amount) / NULLIF(SUM(p.earned_premium), 0) AS loss_ratio
FROM stg_claims c
GROUP BY c.accident_year;
