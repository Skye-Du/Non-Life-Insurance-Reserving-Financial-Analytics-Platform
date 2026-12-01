"""Build loss development triangles from the database."""
import chainladder as cl
import pandas as pd

from reserving_platform.database.connection import query


def load_triangle_data(lob: str | None = None) -> pd.DataFrame:
    where = f"WHERE line_of_business = '{lob}'" if lob else ""
    return query(f"SELECT * FROM mart_claims_development {where}")


def build_triangle(df: pd.DataFrame, value: str = "paid_amount") -> cl.Triangle:
    return cl.Triangle(
        df,
        origin="accident_year",
        development="development_year_end",
        columns=[value],
        cumulative=False,
    ).incr_to_cum()
