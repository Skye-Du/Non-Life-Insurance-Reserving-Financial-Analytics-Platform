"""KPI queries shared by the dashboard and exported reports."""
import pandas as pd

from reserving_platform.config import get_settings
from reserving_platform.database.connection import query


def current_valuation() -> int:
    return int(get_settings()["etl"]["valuation_year"])


def valuation_years() -> list[int]:
    return query("SELECT DISTINCT valuation_year FROM model_reserve_results ORDER BY 1").valuation_year.tolist()


def methods_available() -> set[str]:
    return set(query("SELECT DISTINCT method FROM model_reserve_results").method)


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


def blend_weights(lob: str, value_type: str, valuation_year: int | None = None) -> pd.DataFrame:
    """Learned blend weights by accident-year age group and method."""
    v = valuation_year or current_valuation()
    return query(f"""
        SELECT age_bucket, method, weight, n_obs, basis FROM model_blend_weights
        WHERE lob = '{lob}' AND value_type = '{value_type}' AND valuation_year = {int(v)}
        ORDER BY age_bucket, method
    """)


def ml_importance(value_type: str) -> pd.DataFrame:
    """Gradient boosting permutation importance at the current valuation, largest first."""
    return query(f"""
        SELECT feature_label, importance, importance_sd FROM model_ml_importance
        WHERE value_type = '{value_type}' ORDER BY importance DESC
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
    if method in ("gradient_boosting", "ml_blend", "deep_triangle"):   # projected cell by cell
        table = "model_deep_projections" if method == "deep_triangle" else "model_ml_projections"
        long = query(f"""
            SELECT accident_year, development_lag, value FROM {table}
            WHERE lob = '{lob}' AND value_type = '{value_type}' AND method = '{method}'
              AND valuation_year = {v} AND {_who(grcode)}
        """)
    elif method == "actual":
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


# --------------------------------------------------------------------------- financial & reinsurance

def _company_filter(lob: str, grcode: int | None, alias: str = "") -> str:
    """Single company, or all eligible (modelled) companies in the line."""
    a = f"{alias}." if alias else ""
    if grcode is not None:
        return f"{a}lob = '{lob}' AND {a}grcode = {int(grcode)}"
    return (f"{a}lob = '{lob}' AND {a}grcode IN "
            f"(SELECT grcode FROM model_reserve_results WHERE level = 'company' AND lob = '{lob}')")


def reserve_adequacy(level: str = "industry", lob: str | None = None) -> pd.DataFrame:
    where = f"AND lob = '{lob}'" if lob else ""
    return query(f"SELECT * FROM mart_reserve_adequacy WHERE level = '{level}' {where} ORDER BY lob_name")


def financial_summary(lob: str, grcode: int | None) -> pd.Series:
    return query(f"SELECT * FROM mart_reserve_adequacy WHERE {_who(grcode)} AND lob = '{lob}'").iloc[0]


def loss_ratios_by_accident_year(lob: str, grcode: int | None) -> pd.DataFrame:
    """Booked (at valuation), hindsight (lag 10) and chain ladder ultimate loss ratios by accident year."""
    v = current_valuation()
    return query(f"""
        WITH s AS (
            SELECT accident_year, SUM(earned_prem_net) AS prem,
                   SUM(booked_ultimate_at_valuation) AS booked, SUM(booked_ultimate_at_lag10) AS hindsight
            FROM mart_accident_year_summary WHERE {_company_filter(lob, grcode)} GROUP BY 1
        ),
        m AS (
            SELECT accident_year, SUM(ultimate) AS cl
            FROM model_reserve_results
            WHERE lob = '{lob}' AND {_who(grcode)} AND method = 'chain_ladder'
              AND value_type = 'paid' AND valuation_year = {v}
            GROUP BY 1
        )
        SELECT s.accident_year, s.prem AS earned_prem_net,
               s.booked / NULLIF(s.prem, 0)    AS booked_lr,
               s.hindsight / NULLIF(s.prem, 0) AS hindsight_lr,
               m.cl / NULLIF(s.prem, 0)        AS cl_lr
        FROM s JOIN m USING (accident_year) ORDER BY 1
    """)


def calendar_year_results(lob: str, grcode: int | None) -> pd.DataFrame:
    return query(f"""
        SELECT calendar_year,
               SUM(earned_prem_net)        AS earned_prem_net,
               SUM(paid_in_year)           AS paid_in_year,
               SUM(incurred_in_year)       AS incurred_in_year,
               SUM(current_ay_incurred)    AS current_ay_incurred,
               SUM(prior_year_development) AS prior_year_development,
               SUM(booked_reserve_end)     AS booked_reserve_end,
               SUM(incurred_in_year) / NULLIF(SUM(earned_prem_net), 0)       AS calendar_year_lr,
               SUM(prior_year_development) / NULLIF(SUM(earned_prem_net), 0) AS pyd_pct_premium
        FROM mart_calendar_year WHERE {_company_filter(lob, grcode)}
        GROUP BY 1 ORDER BY 1
    """)


def reinsurance_by_accident_year(lob: str, grcode: int | None) -> pd.DataFrame:
    return query(f"""
        SELECT accident_year,
               SUM(earned_prem_direct) AS direct, SUM(earned_prem_ceded) AS ceded, SUM(earned_prem_net) AS net,
               SUM(earned_prem_ceded) / NULLIF(SUM(earned_prem_direct), 0) AS cession_rate,
               COUNT(*) FILTER (WHERE dq_negative_ceded OR dq_premium_not_additive) AS n_flagged
        FROM mart_reinsurance WHERE {_company_filter(lob, grcode)}
        GROUP BY 1 ORDER BY 1
    """)


def cession_rate_by_line() -> pd.DataFrame:
    """All companies in the file, by line and accident year."""
    return query("""
        SELECT d.lob_name, r.accident_year,
               SUM(earned_prem_ceded) / NULLIF(SUM(earned_prem_direct), 0) AS cession_rate
        FROM mart_reinsurance r JOIN dim_line_of_business d USING (lob)
        GROUP BY ALL ORDER BY 1, 2
    """)


def reinsurance_vs_volatility(lob: str) -> pd.DataFrame:
    """Per modelled company: average cession rate and volatility of its hindsight net loss ratio."""
    return query(f"""
        SELECT c.grcode, c.company_name,
               SUM(r.earned_prem_direct) AS direct_premium,
               SUM(r.earned_prem_ceded) / NULLIF(SUM(r.earned_prem_direct), 0) AS cession_rate,
               STDDEV_SAMP(s.booked_ultimate_at_lag10 / NULLIF(s.earned_prem_net, 0)) AS net_lr_volatility,
               SUM(s.booked_ultimate_at_lag10) / NULLIF(SUM(s.earned_prem_net), 0)  AS net_lr
        FROM mart_reinsurance r
        JOIN mart_accident_year_summary s USING (lob, grcode, accident_year)
        JOIN dim_company c USING (lob, grcode)
        WHERE {_company_filter(lob, None, "r")}
        GROUP BY ALL
        HAVING SUM(r.earned_prem_direct) > 0 AND MIN(s.earned_prem_net) > 0
    """)
