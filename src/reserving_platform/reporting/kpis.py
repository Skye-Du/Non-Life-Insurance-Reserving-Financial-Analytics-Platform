"""KPI queries shared by the dashboard and exported reports."""
import pandas as pd

from reserving_platform.config import get_settings
from reserving_platform.database.connection import query


def current_valuation() -> int:
    return int(get_settings()["etl"]["valuation_year"])


def valuation_years() -> list[int]:
    return query("SELECT DISTINCT valuation_year FROM model_reserve_results ORDER BY 1").valuation_year.tolist()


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


def _who(grcode: int | None) -> str:
    return "level = 'industry'" if grcode is None else f"level = 'company' AND grcode = {int(grcode)}"


def reserve_results(lob: str, grcode: int | None = None, value_type: str = "paid",
                    valuation_year: int | None = None) -> pd.DataFrame:
    """Results by method and accident year, with the actual outcome. grcode=None -> industry level."""
    v = valuation_year or current_valuation()
    return query(f"""
        SELECT * FROM mart_backtest
        WHERE lob = '{lob}' AND value_type = '{value_type}' AND valuation_year = {int(v)} AND {_who(grcode)}
        ORDER BY method, accident_year
    """)


def mack_totals(lob: str, grcode: int | None = None, value_type: str = "paid",
                valuation_year: int | None = None) -> pd.Series:
    """Total reserve, standard error and percentiles across all accident years (one triangle)."""
    v = valuation_year or current_valuation()
    df = query(f"""
        SELECT * FROM model_mack_totals
        WHERE lob = '{lob}' AND value_type = '{value_type}' AND valuation_year = {int(v)} AND {_who(grcode)}
    """)
    return df.iloc[0]


def backtest_summary(level: str = "industry", value_type: str = "paid") -> pd.DataFrame:
    """Reserve error by valuation, line and method (Mack omitted: its point estimate is chain ladder)."""
    return query(f"""
        SELECT * FROM mart_backtest_summary
        WHERE level = '{level}' AND value_type = '{value_type}' AND method != 'mack'
        ORDER BY lob_name, valuation_year, method
    """)


def mack_coverage(level: str = "industry", value_type: str = "paid") -> pd.DataFrame:
    return query(f"""
        SELECT * FROM mart_mack_coverage
        WHERE level = '{level}' AND value_type = '{value_type}'
        ORDER BY lob_name, valuation_year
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


def future_development(lob: str, grcode: int | None, value_type: str, method: str) -> pd.DataFrame:
    """Lower triangle (accident year x lag) at the current valuation.

    method: a model method name (projected by that method) or "actual" (what really emerged later).
    """
    from reserving_platform.modelling.methods import project_triangle

    v = current_valuation()
    if method == "actual":
        column = {"paid": "cum_paid_loss", "incurred": "reported_incurred"}[value_type]
        who = (f"grcode = {int(grcode)}" if grcode is not None else
               f"grcode IN (SELECT grcode FROM model_reserve_results WHERE level='company' AND lob='{lob}')")
        long = query(f"""
            SELECT accident_year, development_lag, SUM({column}) AS value
            FROM fact_loss_development
            WHERE lob = '{lob}' AND NOT is_observed AND {who}
            GROUP BY ALL
        """)
    else:
        res = query(f"""
            SELECT * FROM model_reserve_results
            WHERE lob = '{lob}' AND value_type = '{value_type}' AND method = '{method}'
              AND valuation_year = {v} AND {_who(grcode)}
        """)
        long = project_triangle(res, v)
    return long.pivot(index="accident_year", columns="development_lag", values="value")
