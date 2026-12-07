"""Learned blend of reserving methods (stacking).

For each line, loss basis and accident-year maturity, find weights (non-negative, summing to 1) for
chain ladder, BF, Cape Cod and gradient boosting that best predicted the development that has since
emerged. The blended ultimate is the weighted average of the methods' ultimates.

No hindsight leakage: at valuation V the methods are re-run as at V-1 ... V-J, and each one's projection
of every company's accident years is compared with the latest diagonal known at V. Only data known at V
is used, so the weights could have been estimated at that year-end.

    target   development from V-j to V, actual:     (C_V[y, a+j] - C_V-j[y, a]) / premium
    inputs   development from V-j to V, by method:  (projection_m[y, a+j] - C_V-j[y, a]) / premium
    fit      premium-weighted least squares, weights >= 0, sum to 1, shrunk towards equal weights

Groups with too few observations fall back to the line's pooled weights, then to equal weights; the
`basis` column of the weights table records which was used. Caveat: weights are learned on development
over one to J years and applied to the full ultimate.
"""
import numpy as np
import pandas as pd
from scipy.optimize import nnls

from reserving_platform.modelling.methods import _finish

METHOD = "ml_blend"
# (upper age, label): age = development years known at the valuation (1 = latest accident year)
AGE_BUCKETS = ((1, "1"), (2, "2"), (3, "3"), (5, "4-5"), (99, "6+"))
TRIANGLE_KEYS = ["valuation_year", "level", "lob", "grcode", "value_type", "method"]


def age_bucket(age) -> np.ndarray:
    age = np.asarray(age)
    return np.select([age <= upper for upper, _ in AGE_BUCKETS], [label for _, label in AGE_BUCKETS], "6+")


def method_paths(results: pd.DataFrame, valuation_year: int) -> pd.DataFrame:
    """Vectorised methods.project_triangle for many triangles and methods at one valuation.

    results: chain ladder / BF / Cape Cod / Mack rows (any of TRIANGLE_KEYS, accident_year, latest,
    premium, cdf, elr). Returns <keys>, accident_year, development_lag, value for future cells.
    """
    keys = [k for k in TRIANGLE_KEYS if k in results.columns]
    r = results.assign(age=valuation_year - results.accident_year + 1, _g=pd.to_numeric(results.grcode).fillna(-1))
    gkeys = [k if k != "grcode" else "_g" for k in keys]
    horizon = int(r.age.max())
    cdf_k = r[[*gkeys, "age", "cdf"]].rename(columns={"age": "development_lag", "cdf": "cdf_k"})
    n = (horizon - r.age).clip(lower=0)
    cells = r.loc[r.index.repeat(n)].copy()
    cells["development_lag"] = cells.age + cells.groupby(level=0).cumcount() + 1
    cells = cells.merge(cdf_k, on=[*gkeys, "development_lag"], how="left")
    chain = cells.method.isin(["chain_ladder", "mack"])
    with np.errstate(divide="ignore", invalid="ignore"):
        cells["value"] = np.where(chain, cells.latest * cells.cdf / cells.cdf_k,
                                  cells.latest + cells.elr * cells.premium * (1 / cells.cdf_k - 1 / cells.cdf))
    return cells[[*keys, "accident_year", "development_lag", "value"]].reset_index(drop=True)


def training_rows(valuation_year: int, diagonal: pd.DataFrame, history: dict[int, dict],
                  methods: list[str], lookback_years: int) -> pd.DataFrame:
    """One row per company accident year, loss basis and lookback, with actual and predicted development.

    diagonal: latest diagonal known at the valuation (lob, grcode, accident_year, value_type, actual).
    history: earlier valuation -> {"results": company results, "paths": company projected cells}.
    """
    rows = []
    for j in range(1, lookback_years + 1):
        past = history.get(valuation_year - j)
        if past is None:
            continue
        res = past["results"]
        res = res[(res.level == "company") & res.method.isin(methods)]
        base = (res[res.method == methods[0]][["lob", "grcode", "accident_year", "value_type", "latest", "premium"]])
        paths = past["paths"]
        paths = paths[(paths.level == "company") & paths.method.isin(methods)]
        target_lag = (valuation_year - paths.accident_year + 1)
        pred = (paths[paths.development_lag == target_lag]
                .set_index(["lob", "grcode", "accident_year", "value_type", "method"]).value
                .unstack("method").reset_index())
        df = base.merge(pred, on=["lob", "grcode", "accident_year", "value_type"]).merge(
            diagonal, on=["lob", "grcode", "accident_year", "value_type"])
        df = df[df.premium > 0]
        age = valuation_year - j - df.accident_year + 1
        out = pd.DataFrame({"lob": df.lob, "value_type": df.value_type, "age_bucket": age_bucket(age),
                            "lookback": j, "premium": df.premium,
                            "actual": (df.actual - df.latest) / df.premium})
        for m in methods:
            out[m] = (df[m] - df.latest) / df.premium if m in df else np.nan
        rows.append(out)
    if not rows:
        return pd.DataFrame(columns=["lob", "value_type", "age_bucket", "lookback", "premium", "actual", *methods])
    df = pd.concat(rows, ignore_index=True).dropna()
    # Erratic or broken triangles (development of more than 5x premium) would dominate the fit
    return df[(df[["actual", *methods]].abs() <= 5).all(axis=1)]


def solve_weights(X: np.ndarray, y: np.ndarray, w: np.ndarray, shrinkage: float) -> np.ndarray:
    """min sum w (Xb - y)^2 + alpha |b - 1/M|^2  subject to b >= 0, sum b = 1.

    alpha = shrinkage x average diagonal of the weighted X'X, so shrinkage is scale free. The sum
    constraint is imposed as a heavily weighted extra row of a non-negative least squares problem.
    """
    m = X.shape[1]
    sw = np.sqrt(w / w.sum())
    A, b = X * sw[:, None], y * sw
    alpha = shrinkage * np.trace(A.T @ A) / m
    big = 1e3 * (np.sqrt(np.trace(A.T @ A)) + 1)
    A = np.vstack([A, np.sqrt(alpha) * np.eye(m), big * np.ones((1, m))])
    b = np.concatenate([b, np.full(m, np.sqrt(alpha) / m), [big]])
    coef, _ = nnls(A, b, maxiter=50 * m)
    return coef / coef.sum()


def fit_weights(rows: pd.DataFrame, methods: list[str], lobs: list[str], value_types: list[str],
                min_rows: int, shrinkage: float) -> pd.DataFrame:
    """Weights for every line x loss basis x age bucket (long: ..., method, weight, n_obs, basis)."""
    def solve(d):
        return solve_weights(d[methods].to_numpy(), d.actual.to_numpy(), d.premium.to_numpy(), shrinkage)

    out = []
    for lob in lobs:
        for vt in value_types:
            line = rows[(rows.lob == lob) & (rows.value_type == vt)]
            pooled = solve(line) if len(line) >= min_rows else None
            for _, label in AGE_BUCKETS:
                d = line[line.age_bucket == label]
                if len(d) >= min_rows:
                    weights, basis = solve(d), "age group"
                elif pooled is not None:
                    weights, basis = pooled, "line"
                else:
                    weights, basis = np.full(len(methods), 1 / len(methods)), "equal"
                out += [(lob, vt, label, m, wt, len(d), basis) for m, wt in zip(methods, weights, strict=True)]
    return pd.DataFrame(out, columns=["lob", "value_type", "age_bucket", "method", "weight", "n_obs", "basis"])


def apply_weights(results: pd.DataFrame, paths: pd.DataFrame, weights: pd.DataFrame,
                  valuation_year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Blended results (methods.py layout, both levels) and blended projected cells.

    A method with a missing ultimate for a row is dropped and the other weights rescaled.
    """
    methods = list(weights.method.unique())
    wide = weights.pivot_table(index=["lob", "value_type", "age_bucket"], columns="method", values="weight")

    def blend(df: pd.DataFrame, index: list[str], value: str) -> pd.DataFrame:
        v = (df.assign(_g=pd.to_numeric(df.grcode).fillna(-1)).set_index([*index, "_g", "method"])[value]
             .unstack("method").reindex(columns=methods).reset_index())
        v = v.dropna(subset=methods, how="all")
        v["age_bucket"] = age_bucket(valuation_year - v.accident_year + 1)
        wt = wide.reindex(pd.MultiIndex.from_frame(v[["lob", "value_type", "age_bucket"]]))[methods].to_numpy()
        vals = v[methods].to_numpy()
        wt = np.where(np.isnan(vals), 0, wt)
        with np.errstate(invalid="ignore", divide="ignore"):
            v["blend"] = np.nansum(vals * wt, axis=1) / wt.sum(axis=1)
        v["grcode"] = v._g.where(v._g != -1)
        return v

    res = results[results.method.isin(methods)]
    b = blend(res, ["level", "lob", "value_type", "accident_year"], "ultimate")
    base = (res[res.method == methods[0]].assign(_g=lambda d: pd.to_numeric(d.grcode).fillna(-1))
            [["level", "lob", "_g", "value_type", "accident_year", "latest", "premium"]])
    b = b.merge(base, on=["level", "lob", "_g", "value_type", "accident_year"], how="left")
    dev = b[["level", "lob", "grcode", "value_type", "accident_year", "latest", "premium"]].copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        dev["cdf"] = np.where(b.latest != 0, b.blend / b.latest, np.nan)
    blended = _finish(dev, b.blend, METHOD)
    blended["grcode"] = blended.grcode.astype(object).where(blended.level == "company", None)

    p = blend(paths[paths.method.isin(methods)], ["level", "lob", "value_type", "accident_year", "development_lag"],
              "value")
    blended_paths = p[["level", "lob", "grcode", "value_type", "accident_year", "development_lag"]].assign(
        value=p.blend, method=METHOD)
    blended_paths["grcode"] = blended_paths.grcode.astype(object).where(blended_paths.level == "company", None)
    return blended, blended_paths
