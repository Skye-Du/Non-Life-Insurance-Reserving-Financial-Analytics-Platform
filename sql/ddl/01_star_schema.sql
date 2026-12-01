-- Target dimensional model (reference design; adapt to the real dataset).
-- Staging tables (stg_*) are created by the ETL; marts are built in sql/marts.

CREATE TABLE IF NOT EXISTS dim_policy (
    policy_id         VARCHAR PRIMARY KEY,
    line_of_business  VARCHAR,
    region            VARCHAR,
    inception_date    DATE,
    expiry_date       DATE
);

CREATE TABLE IF NOT EXISTS dim_date (
    date_key   DATE PRIMARY KEY,
    year       INTEGER,
    quarter    INTEGER,
    month      INTEGER
);

CREATE TABLE IF NOT EXISTS fact_claim_transactions (
    claim_id          VARCHAR,
    policy_id         VARCHAR,
    accident_date     DATE,
    report_date       DATE,
    transaction_date  DATE,
    paid_amount       DOUBLE,
    case_reserve      DOUBLE
);

CREATE TABLE IF NOT EXISTS fact_premium (
    policy_id        VARCHAR,
    period_year      INTEGER,
    written_premium  DOUBLE,
    earned_premium   DOUBLE
);
