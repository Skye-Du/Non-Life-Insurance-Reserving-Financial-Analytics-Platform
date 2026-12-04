"""Fit all reserving methods at every valuation year and write results to the database.

python -m reserving_platform.modelling.run_models

Each valuation year V uses only cells with calendar_year <= V (the triangle known at that date).
The current valuation (etl.valuation_year) is the one reported on; the earlier ones feed the backtest.
"""
import time
import warnings

import pandas as pd

from reserving_platform.config import get_settings
from reserving_platform.database.connection import get_connection, run_sql_dir
from reserving_platform.modelling.methods import OUTPUT_COLUMNS, run_all
from reserving_platform.modelling.triangles import build_triangle, industry_triangle, load_development

KEYS = ["valuation_year", "level", "lob", "grcode", "value_type"]


def run_valuation(valuation_year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = get_settings()["modelling"]
    bf = cfg["bornhuetter_ferguson"]
    tri = build_triangle(load_development(valuation_year))
    # Small/erratic company triangles give divide-by-zero warnings; those results are NaN.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results, totals = run_all(tri, industry_triangle(tri), cfg["values"],
                                  bf["apriori_mature_years"], bf["apriori_override"])
    results["valuation_year"] = valuation_year
    totals["valuation_year"] = valuation_year
    print(f"  {valuation_year}: {tri.shape[0]} company triangles, {tri.shape[2]}x{tri.shape[3]}")
    return results, totals


def run() -> pd.DataFrame:
    cfg = get_settings()
    years = sorted(set(cfg["modelling"]["valuation_years"]) | {cfg["etl"]["valuation_year"]})
    start = time.time()
    print(f"Fitting models at valuations {years[0]}-{years[-1]}")
    parts = [run_valuation(v) for v in years]
    results = pd.concat([p[0] for p in parts], ignore_index=True)
    results = results[KEYS + ["accident_year"] + OUTPUT_COLUMNS]
    totals = pd.concat([p[1] for p in parts], ignore_index=True)
    totals = totals[KEYS + [c for c in OUTPUT_COLUMNS if c not in ("elr", "cdf")]]

    with get_connection() as con:
        for name, df in (("model_reserve_results", results), ("model_mack_totals", totals)):
            con.register("tmp_df", df)
            con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM tmp_df")
            con.unregister("tmp_df")
    run_sql_dir("models")   # backtest views comparing results with actual outcomes

    print(f"{len(results):,} result rows in {time.time() - start:.0f}s")
    current = results[(results.valuation_year == cfg["etl"]["valuation_year"]) & (results.level == "industry")]
    print(current.groupby(["lob", "value_type", "method"])[["latest", "ultimate", "ibnr"]].sum().round(0))
    return results


if __name__ == "__main__":
    run()
