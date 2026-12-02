"""Fit reserving models at industry and company level and write results to the database.

python -m reserving_platform.modelling.run_models
"""
import warnings

import pandas as pd

from reserving_platform.config import get_settings
from reserving_platform.database.connection import get_connection, run_sql_dir
from reserving_platform.modelling.methods import run_all
from reserving_platform.modelling.triangles import build_triangle, industry_triangle, load_observed

RESULT_COLUMNS = ["level", "lob", "grcode", "accident_year", "value_type", "method",
                  "latest", "ultimate", "ibnr", "std_err"]


def run() -> pd.DataFrame:
    value_types = get_settings()["modelling"]["values"]
    tri = build_triangle(load_observed())

    # Small/erratic company triangles produce divide-by-zero warnings; results are NaN there.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        industry = run_all(industry_triangle(tri), value_types).assign(level="industry", grcode=None)
        company = run_all(tri, value_types).assign(level="company")

    results = pd.concat([industry, company], ignore_index=True)[RESULT_COLUMNS]
    with get_connection() as con:
        con.register("res", results)
        con.execute("CREATE OR REPLACE TABLE model_reserve_results AS SELECT * FROM res")
    run_sql_dir("models")   # backtest views that compare results with actual outcomes

    print(f"{tri.shape[0]} company triangles; {len(results):,} result rows")
    print(results[results.level == "industry"]
          .groupby(["lob", "value_type", "method"])[["latest", "ultimate", "ibnr"]].sum().round(0))
    return results


if __name__ == "__main__":
    run()
