"""Financial KPIs read from the analytical database."""
import pandas as pd

from reserving_platform.database.connection import query


def loss_ratio_by_year() -> pd.DataFrame:
    return query("SELECT * FROM mart_loss_ratio ORDER BY accident_year")


def reserve_summary() -> pd.DataFrame:
    return query("""
        SELECT method, SUM(latest) AS paid_to_date, SUM(ultimate) AS ultimate, SUM(ibnr) AS ibnr
        FROM model_reserve_results GROUP BY method
    """)
