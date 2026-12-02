"""KPI queries shared by the dashboard and exported reports."""
import pandas as pd

from reserving_platform.database.connection import query


def lines_of_business() -> pd.DataFrame:
    return query("SELECT lob, lob_name FROM dim_line_of_business ORDER BY lob_name")


def companies(lob: str) -> pd.DataFrame:
    """Companies with model results for a line, largest premium first."""
    return query(f"""
        SELECT c.grcode, c.company_name, SUM(s.earned_prem_net) AS earned_prem_net
        FROM dim_company c
        JOIN mart_accident_year_summary s USING (lob, grcode)
        WHERE c.lob = '{lob}'
          AND (c.lob, c.grcode) IN (SELECT lob, grcode FROM model_reserve_results WHERE level = 'company')
        GROUP BY ALL ORDER BY earned_prem_net DESC
    """)


def lob_summary(lob: str) -> pd.DataFrame:
    return query(f"SELECT * FROM mart_lob_summary WHERE lob = '{lob}' ORDER BY accident_year")


def reserve_results(lob: str, grcode: int | None = None, value_type: str = "paid") -> pd.DataFrame:
    """Model results by accident year with actual outcome. grcode=None -> industry level."""
    who = "level = 'industry'" if grcode is None else f"level = 'company' AND grcode = {int(grcode)}"
    return query(f"""
        SELECT * FROM mart_backtest
        WHERE lob = '{lob}' AND value_type = '{value_type}' AND {who}
        ORDER BY method, accident_year
    """)


def backtest_scorecard(level: str = "industry") -> pd.DataFrame:
    """Reserve error vs actual by line, value type and method.

    reserve_error_pct = (predicted reserve - actual reserve) / actual reserve, summed over accident years.
    For company level, also the median absolute company error.
    """
    return query(f"""
        WITH by_entity AS (
            SELECT lob, grcode, value_type, method,
                   SUM(ibnr) AS predicted_reserve, SUM(actual_reserve) AS actual_reserve
            FROM mart_backtest WHERE level = '{level}'
            GROUP BY ALL
        )
        SELECT b.lob, d.lob_name, value_type, method,
               COUNT(*)                                   AS n_triangles,
               SUM(predicted_reserve)                     AS predicted_reserve,
               SUM(actual_reserve)                        AS actual_reserve,
               (SUM(predicted_reserve) - SUM(actual_reserve)) / NULLIF(SUM(actual_reserve), 0)
                                                          AS reserve_error_pct,
               MEDIAN(ABS(predicted_reserve - actual_reserve) / NULLIF(ABS(actual_reserve), 0))
                                                          AS median_abs_error_pct
        FROM by_entity b JOIN dim_line_of_business d USING (lob)
        GROUP BY ALL ORDER BY d.lob_name, value_type, method
    """)


def triangle(lob: str, grcode: int | None, value_column: str = "cum_paid_loss") -> pd.DataFrame:
    """Cumulative triangle (accident year x lag), observed cells only. grcode=None -> eligible-company total."""
    who = (f"grcode = {int(grcode)}" if grcode is not None else
           f"grcode IN (SELECT grcode FROM model_reserve_results WHERE level='company' AND lob='{lob}')")
    df = query(f"""
        SELECT accident_year, development_lag, SUM({value_column}) AS value
        FROM fact_loss_development
        WHERE lob = '{lob}' AND is_observed AND {who}
        GROUP BY ALL
    """)
    return df.pivot(index="accident_year", columns="development_lag", values="value").sort_index()
