"""Reserving methods.

All deterministic methods start from one `development_frame`: one row per (index, accident year)
holding the latest diagonal, earned premium and the volume-weighted chain ladder age-to-ultimate
factor (CDF) for that accident year's age. Each method then returns a long DataFrame with columns
<index cols>, accident_year, method, latest, premium, cdf, ultimate, ibnr, elr, std_err,
reserve_p05, reserve_p75, reserve_p95 (NaN where a method does not produce the value).

    Chain ladder          ultimate = latest * CDF
    Bornhuetter-Ferguson  ultimate = latest + ELR * premium * (1 - 1/CDF),  ELR given a priori
    Cape Cod              same as BF, ELR = sum(latest) / sum(premium / CDF) per triangle
    Mack                  chain ladder ultimate + Mack (1993) standard error, lognormal percentiles
"""
from statistics import NormalDist

import chainladder as cl
import numpy as np
import pandas as pd

from reserving_platform.modelling.triangles import per_origin_frame

OUTPUT_COLUMNS = ["method", "latest", "premium", "cdf", "ultimate", "ibnr", "elr",
                  "std_err", "reserve_p05", "reserve_p75", "reserve_p95"]
PERCENTILES = {"reserve_p05": 0.05, "reserve_p75": 0.75, "reserve_p95": 0.95}


# --------------------------------------------------------------------------- development

def development_frame(losses: cl.Triangle, premium: cl.Triangle) -> pd.DataFrame:
    """Latest, premium and age-to-ultimate CDF per (index, accident year).

    CDFs are volume-weighted all-year averages with no tail factor, so "ultimate" means
    development to the oldest accident year's age.
    """
    model = cl.Chainladder().fit(losses)
    out = per_origin_frame(losses.latest_diagonal, "latest")
    out["premium"] = per_origin_frame(premium.latest_diagonal, "premium")["premium"].values

    # chainladder stores zero cells as NaN; zero losses to date is a real value
    out[["latest", "premium"]] = out[["latest", "premium"]].fillna(0)

    # cdf_ is indexed by development age. Accident year i (0 = oldest) of n is at age n - i,
    # whose age-to-ultimate factor is column n - 1 - i (the oldest year gets 1.0).
    cdf = np.asarray(model.cdf_.set_backend("numpy").values)[:, 0, 0, :]
    n = len(losses.origin)
    per_origin = cdf[:, [n - 1 - i for i in range(n)]]
    # A CDF <= 0 (from negative cumulative values in erratic company triangles) is meaningless and
    # makes BF's 1 - 1/CDF explode, so treat it as missing.
    valid = np.isfinite(per_origin) & (per_origin > 0)
    out["cdf"] = np.where(valid, per_origin, np.nan).ravel()
    return out


def _finish(dev: pd.DataFrame, ultimate: pd.Series, method: str, elr=np.nan) -> pd.DataFrame:
    out = dev.copy()
    out["method"] = method
    out["ultimate"] = ultimate
    out["ibnr"] = out["ultimate"] - out["latest"]
    out["elr"] = elr
    for col in ["std_err", *PERCENTILES]:
        out[col] = np.nan
    keys = [c for c in out.columns if c not in OUTPUT_COLUMNS]
    return out[keys + OUTPUT_COLUMNS]


# --------------------------------------------------------------------------- methods

def chain_ladder(dev: pd.DataFrame) -> pd.DataFrame:
    """Deterministic volume-weighted chain ladder."""
    return _finish(dev, dev["latest"] * dev["cdf"], "chain_ladder")


def bornhuetter_ferguson(dev: pd.DataFrame, elr: pd.Series | float) -> pd.DataFrame:
    """Bornhuetter-Ferguson. `elr` = a priori expected loss ratio, scalar or aligned to `dev` rows.

    IBNR = ELR x premium x (1 - 1/CDF): the expected unreported share of the a priori ultimate,
    so it does not depend on how much has emerged so far (stable for immature years).
    """
    elr = pd.Series(np.broadcast_to(np.asarray(elr, dtype=float), len(dev)), index=dev.index)
    pct_unreported = 1 - 1 / dev["cdf"]
    ultimate = dev["latest"] + elr * dev["premium"] * pct_unreported
    return _finish(dev, ultimate, "bornhuetter_ferguson", elr)


def cape_cod(dev: pd.DataFrame) -> pd.DataFrame:
    """Cape Cod (Stanard-Buhlmann): BF with the ELR estimated from the triangle itself.

    ELR = sum(latest) / sum(premium / CDF), i.e. losses to date over "used-up" premium,
    pooled across all accident years of each triangle.
    """
    keys = [c for c in dev.columns if c not in ("accident_year", "latest", "premium", "cdf")]
    used_up = dev["premium"] / dev["cdf"]
    num = dev["latest"].groupby([dev[k] for k in keys]).transform("sum")
    den = used_up.groupby([dev[k] for k in keys]).transform("sum")
    elr = num / den.replace(0, np.nan)
    out = bornhuetter_ferguson(dev, elr)
    out["method"] = "cape_cod"
    return out


def mack(losses: cl.Triangle, dev: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mack chain ladder: chain ladder ultimate plus process + parameter standard error.

    Returns (per accident year results, per triangle totals). Percentiles assume the reserve is
    lognormal with Mack's mean and standard error.
    """
    model = cl.MackChainladder().fit(losses)
    out = chain_ladder(dev)
    out["method"] = "mack"
    se = per_origin_frame(model.mack_std_err_, "std_err")["std_err"].values
    out["std_err"] = np.where(out["latest"] == 0, 0.0, se)   # no losses -> no CL reserve, no error
    for col, q in PERCENTILES.items():
        out[col] = lognormal_quantile(out["ibnr"], out["std_err"], q)

    # Totals across accident years (std errors are correlated, so not a simple sum)
    keys = [c for c in out.columns if c not in OUTPUT_COLUMNS and c != "accident_year"]
    totals = out.groupby(keys, as_index=False)[["latest", "premium", "ultimate", "ibnr"]].sum(min_count=1)
    total_se = np.asarray(model.total_mack_std_err_).ravel()
    totals = totals.merge(_long_index(losses, total_se, "std_err"), on=keys)
    for col, q in PERCENTILES.items():
        totals[col] = lognormal_quantile(totals["ibnr"], totals["std_err"], q)
    return out, totals.assign(method="mack")


def lognormal_quantile(mean, sd, q: float) -> np.ndarray:
    """q-quantile of a lognormal with the given mean and standard deviation.

    Degenerate cases: sd == 0 -> the mean; mean <= 0 or missing sd -> NaN.
    """
    mean, sd = np.asarray(mean, float), np.asarray(sd, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma = np.sqrt(np.log1p((sd / mean) ** 2))
        mu = np.log(mean) - sigma ** 2 / 2
        res = np.exp(mu + sigma * NormalDist().inv_cdf(q))
    res = np.where(sd == 0, mean, res)
    return np.where((mean > 0) | (sd == 0), res, np.nan)


def _long_index(tri: cl.Triangle, values: np.ndarray, name: str) -> pd.DataFrame:
    out = tri.index.reset_index(drop=True).copy()
    out[name] = values
    return out


# --------------------------------------------------------------------------- projected triangle

def project_triangle(results: pd.DataFrame, valuation_year: int) -> pd.DataFrame:
    """Expected cumulative value at every future lag for one triangle and one method.

    `results` holds one method's rows for one triangle (accident_year, latest, premium, cdf, elr).
    Accident year y is at age a = valuation_year - y + 1; the CDF for any age k is read from the
    accident year that is at age k, so every lag of the triangle is covered.

        chain ladder / Mack:  C(k) = latest * CDF(a) / CDF(k)
        BF / Cape Cod:        C(k) = latest + ELR * premium * (1/CDF(k) - 1/CDF(a))

    At the last lag (CDF = 1) both equal the method's ultimate. Returns long rows
    (accident_year, development_lag, value) for future cells only (lag > a).
    """
    r = results.assign(age=valuation_year - results["accident_year"] + 1)
    cdf_by_age = r.set_index("age")["cdf"]
    method = r["method"].iloc[0]
    rows = []
    for row in r.itertuples():
        for k in range(row.age + 1, int(r["age"].max()) + 1):
            cdf_k = cdf_by_age.get(k, np.nan)
            if method in ("chain_ladder", "mack"):
                value = row.latest * row.cdf / cdf_k
            else:
                value = row.latest + row.elr * row.premium * (1 / cdf_k - 1 / row.cdf)
            rows.append((row.accident_year, k, value))
    return pd.DataFrame(rows, columns=["accident_year", "development_lag", "value"])


# --------------------------------------------------------------------------- orchestration

def apriori_elr(cl_industry: pd.DataFrame, mature_years: int, overrides: dict | None = None) -> pd.Series:
    """A priori ELR per line: industry chain ladder ultimate / premium over the oldest accident years."""
    oldest = cl_industry.sort_values("accident_year").groupby("lob").head(mature_years)
    sums = oldest.groupby("lob")[["ultimate", "premium"]].sum()
    elr = sums["ultimate"] / sums["premium"]
    for lob, value in (overrides or {}).items():
        elr[lob] = value
    return elr


def run_all(tri: cl.Triangle, industry: cl.Triangle, value_types: list[str],
            mature_years: int, elr_overrides: dict | None = None,
            include_mack: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every method for every value type at industry and company level.

    Returns (per accident year results, per triangle Mack totals), both with `level`, `lob`,
    `grcode` (NULL for industry) and `value_type` columns. include_mack=False skips Mack (faster;
    used for the extra valuations the learned blend needs), and the totals are then empty.
    """
    results, totals = [], []
    for value in value_types:
        dev_ind = development_frame(industry[value], industry["premium"])
        cl_ind = chain_ladder(dev_ind)
        elr = apriori_elr(cl_ind, mature_years, elr_overrides)

        for level, t, dev in (("industry", industry, dev_ind),
                              ("company", tri, development_frame(tri[value], tri["premium"]))):
            frames = [
                cl_ind if level == "industry" else chain_ladder(dev),
                bornhuetter_ferguson(dev, dev["lob"].map(elr)),
                cape_cod(dev),
            ]
            extra = {"level": level, "value_type": value}
            if level == "industry":
                extra["grcode"] = None
            if include_mack:
                mack_res, mack_tot = mack(t[value], dev)
                frames.append(mack_res)
                totals.append(mack_tot.assign(**extra))
            results += [f.assign(**extra) for f in frames]
    return pd.concat(results, ignore_index=True), (pd.concat(totals, ignore_index=True) if totals
                                                   else pd.DataFrame())
