"""Fit all reserving methods at every valuation year and write results to the database.

python -m reserving_platform.modelling.run_models

Each valuation year V uses only cells with calendar_year <= V (the triangle known at that date).
The current valuation (etl.valuation_year) is the one reported on; the earlier ones feed the backtest.

Machine learning methods (modelling/ml.py, modelling/blend.py) run at the same valuations. The learned
blend also needs the methods as at V-1 ... V-J, so a few extra, earlier valuations are fitted (without
Mack) and used only to learn the blend weights.
"""
import time
import warnings

import pandas as pd

from reserving_platform.config import get_settings
from reserving_platform.database.connection import get_connection, run_sql_dir
from reserving_platform.modelling import blend
from reserving_platform.modelling.deep_triangle import merge_into_results
from reserving_platform.modelling.methods import OUTPUT_COLUMNS, run_all
from reserving_platform.modelling.ml import VALUES, gradient_boosting
from reserving_platform.modelling.triangles import build_triangle, industry_triangle, load_development

KEYS = ["valuation_year", "level", "lob", "grcode", "value_type"]
TRADITIONAL = ["chain_ladder", "bornhuetter_ferguson", "cape_cod"]


def run_valuation(valuation_year: int, include_mack: bool = True) -> dict:
    """Every method at one valuation: results, Mack totals, projected cells, latest diagonal, GBM model."""
    cfg = get_settings()["modelling"]
    bf, ml = cfg["bornhuetter_ferguson"], cfg.get("machine_learning", {})
    df = load_development(valuation_year)
    tri = build_triangle(df)
    # Small/erratic company triangles give divide-by-zero warnings; those results are NaN.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results, totals = run_all(tri, industry_triangle(tri), cfg["values"], bf["apriori_mature_years"],
                                  bf["apriori_override"], include_mack=include_mack)
    gb_results, gb_paths, model = gradient_boosting(df, valuation_year, ml.get("gbm"))
    results = pd.concat([results, gb_results], ignore_index=True).assign(valuation_year=valuation_year)
    paths = pd.concat([blend.method_paths(results[results.method.isin(TRADITIONAL)], valuation_year), gb_paths],
                      ignore_index=True)
    diagonal = (df.sort_values("calendar_year").groupby(["lob", "grcode", "accident_year"]).tail(1)
                .melt(id_vars=["lob", "grcode", "accident_year"], value_vars=list(VALUES.values()),
                      var_name="column", value_name="actual"))
    diagonal["value_type"] = diagonal.column.map({c: v for v, c in VALUES.items()})
    print(f"  {valuation_year}: {tri.shape[0]} company triangles, {tri.shape[2]}x{tri.shape[3]}"
          + ("" if include_mack else " (for blend weights only)"))
    return {"results": results, "totals": totals.assign(valuation_year=valuation_year), "paths": paths,
            "diagonal": diagonal.drop(columns="column"), "model": model}


def run() -> pd.DataFrame:
    cfg = get_settings()
    ml = cfg["modelling"].get("machine_learning", {})
    lookback = ml.get("blend_lookback_years", 3)
    methods = ml.get("blend_methods", [*TRADITIONAL, "gradient_boosting"])
    years = sorted(set(cfg["modelling"]["valuation_years"]) | {cfg["etl"]["valuation_year"]})
    current = cfg["etl"]["valuation_year"]
    first_ay = int(load_development(years[0]).accident_year.min())
    extra = sorted({v - j for v in years for j in range(1, lookback + 1)} - set(years))
    extra = [v for v in extra if v > first_ay]          # need at least two accident years

    start = time.time()
    print(f"Fitting models at valuations {years[0]}-{years[-1]} (blend history from {min(extra + years)})")
    fitted = {v: run_valuation(v, include_mack=v in years) for v in sorted(extra + years)}

    weights, blended, projections = [], [], []
    for v in years:
        rows = blend.training_rows(v, fitted[v]["diagonal"], fitted, methods, lookback)
        w = blend.fit_weights(rows, methods, sorted(cfg["etl"]["lines_of_business"]), cfg["modelling"]["values"],
                              ml.get("blend_min_rows", 30), ml.get("blend_shrinkage", 0.1))
        weights.append(w.assign(valuation_year=v))
        res, paths = blend.apply_weights(fitted[v]["results"], fitted[v]["paths"], w, v)
        blended.append(res.assign(valuation_year=v))
        if v == current:
            ml_paths = fitted[v]["paths"].query("method == 'gradient_boosting'")
            projections = pd.concat([ml_paths, paths], ignore_index=True).assign(valuation_year=v)

    results = pd.concat([fitted[v]["results"] for v in years] + blended, ignore_index=True)
    results = results[KEYS + ["accident_year"] + OUTPUT_COLUMNS]
    totals = pd.concat([fitted[v]["totals"] for v in years], ignore_index=True)
    totals = totals[KEYS + [c for c in OUTPUT_COLUMNS if c not in ("elr", "cdf")]]
    weights = pd.concat(weights, ignore_index=True)[
        ["valuation_year", "lob", "value_type", "age_bucket", "method", "weight", "n_obs", "basis"]]
    importance = fitted[current]["model"].importance().assign(valuation_year=current)
    projections = projections[["valuation_year", "level", "lob", "grcode", "value_type", "method",
                               "accident_year", "development_lag", "value"]]

    with get_connection() as con:
        for name, df in (("model_reserve_results", results), ("model_mack_totals", totals),
                         ("model_blend_weights", weights), ("model_ml_importance", importance),
                         ("model_ml_projections", projections)):
            con.register("tmp_df", df)
            con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM tmp_df")
            con.unregister("tmp_df")
    run_sql_dir("models")   # backtest views comparing results with actual outcomes
    merge_into_results()     # keep DeepTriangle results (from `make deep`), if any, in the results table

    print(f"{len(results):,} result rows in {time.time() - start:.0f}s")
    now = results[(results.valuation_year == current) & (results.level == "industry")]
    print(now.groupby(["lob", "value_type", "method"])[["latest", "ultimate", "ibnr"]].sum().round(0))
    return results


if __name__ == "__main__":
    run()
