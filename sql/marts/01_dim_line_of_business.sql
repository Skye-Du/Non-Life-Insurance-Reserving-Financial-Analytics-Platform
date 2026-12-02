CREATE OR REPLACE TABLE dim_line_of_business AS
SELECT DISTINCT lob, lob_name
FROM stg_schedule_p
ORDER BY lob;
