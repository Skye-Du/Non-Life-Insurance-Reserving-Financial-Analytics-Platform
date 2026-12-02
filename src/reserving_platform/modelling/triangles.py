"""Build loss development triangles from the analytical database."""
import chainladder as cl
import numpy as np
import pandas as pd

from reserving_platform.config import get_settings
from reserving_platform.database.connection import query

# Triangle column -> fact table column
VALUE_COLUMNS = {
    "paid": "cum_paid_loss",
    "incurred": "reported_incurred",
    "premium": "earned_prem_net",
}


def eligible_companies() -> pd.DataFrame:
    """Companies that pass the data-quality rules in settings.yaml."""
    cfg = get_settings()["modelling"]
    sql = """
        SELECT c.lob, c.grcode
        FROM dim_company c
        JOIN (SELECT lob, grcode, SUM(earned_prem_net) AS prem
              FROM fact_loss_development WHERE development_lag = 1 GROUP BY ALL) p USING (lob, grcode)
        WHERE p.prem >= {min_prem} {full}
    """.format(
        min_prem=cfg["min_earned_premium"],
        full="AND NOT c.dq_incomplete_triangle" if cfg["require_full_triangle"] else "",
    )
    return query(sql)


def load_observed(lob: str | None = None) -> pd.DataFrame:
    """Upper-triangle (known at valuation) data for eligible companies."""
    where = f"AND f.lob = '{lob}'" if lob else ""
    df = query(f"SELECT f.* FROM fact_loss_development f WHERE f.is_observed {where}")
    return df.merge(eligible_companies(), on=["lob", "grcode"])


def build_triangle(df: pd.DataFrame) -> cl.Triangle:
    """Company-level triangle: index (lob, grcode), columns paid / incurred / premium."""
    df = df.rename(columns={v: k for k, v in VALUE_COLUMNS.items()})
    return cl.Triangle(
        df,
        origin="accident_year",
        development="calendar_year",
        index=["lob", "grcode"],
        columns=list(VALUE_COLUMNS),
        cumulative=True,
    ).set_backend("numpy")


def industry_triangle(tri: cl.Triangle) -> cl.Triangle:
    """All eligible companies summed by line of business."""
    return tri.groupby("lob").sum()


def per_origin_frame(tri: cl.Triangle, name: str) -> pd.DataFrame:
    """Long frame of a per-origin result (latest diagonal, ultimate, std err...).

    Takes the last development column, so works for both (.., 1) and (.., n_dev) shaped triangles.
    Returns columns: <index cols>, accident_year, <name>.
    """
    values = np.asarray(tri.set_backend("numpy").values)[:, 0, :, -1]   # (n_index, n_origin)
    idx = tri.index.reset_index(drop=True)
    years = pd.DatetimeIndex(tri.origin.to_timestamp()).year
    out = idx.loc[idx.index.repeat(len(years))].reset_index(drop=True)
    out["accident_year"] = np.tile(years, len(idx))
    out[name] = values.ravel()
    return out
