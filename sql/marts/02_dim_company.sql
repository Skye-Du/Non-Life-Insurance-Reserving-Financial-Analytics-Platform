-- One row per company per line of business (a group can write several lines).
CREATE OR REPLACE TABLE dim_company AS
SELECT
    lob,
    grcode,
    ANY_VALUE(company_name)            AS company_name,
    ANY_VALUE(is_single_entity)        AS is_single_entity,
    ANY_VALUE(posted_reserves_2007)    AS posted_reserves_2007,
    COUNT(DISTINCT accident_year)      AS n_accident_years,
    BOOL_OR(dq_nonpositive_premium)    AS dq_nonpositive_premium,
    BOOL_OR(dq_incomplete_triangle)    AS dq_incomplete_triangle,
    SUM(CASE WHEN dq_negative_paid THEN 1 ELSE 0 END) AS n_negative_paid_cells
FROM stg_schedule_p
GROUP BY lob, grcode;
