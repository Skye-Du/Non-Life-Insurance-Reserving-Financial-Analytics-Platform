"""Deterministic close pack for one calendar year-end.

Uses only information known at the close (calendar_year <= close year): no hindsight cells.

Tables written (all with a close_year column; grcode NULL = industry, i.e. all eligible companies):
    close_rollforward   booked reserve roll-forward per line / company
    close_ave           actual vs expected paid & incurred development in the close year
    close_model_vs_booked  booked reserve vs chain ladder / BF / Cape Cod reserve at the close
    close_exceptions    rule-based exceptions with severity, plus ANOMALY flags from close/anomaly.py
    close_anomalies     anomaly score, features and drivers per company (Isolation Forest)
"""
import numpy as np
import pandas as pd

from reserving_platform.close.anomaly import anomaly_exceptions, detect_anomalies
from reserving_platform.config import get_settings
from reserving_platform.database.connection import get_connection, query
from reserving_platform.modelling.methods import project_triangle
from reserving_platform.modelling.triangles import eligible_companies

KEYS = ["lob", "grcode"]
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}


def _with_industry(df: pd.DataFrame, sum_cols: list[str]) -> pd.DataFrame:
    """Append industry rows (grcode NULL) summing the company rows of each line."""
    ind = df.groupby("lob", as_index=False)[sum_cols].sum(min_count=1)
    ind["grcode"] = pd.NA
    out = pd.concat([df.assign(level="company"), ind.assign(level="industry")], ignore_index=True)
    out["grcode"] = out["grcode"].astype("Int64")
    return out


# --------------------------------------------------------------------------- roll-forward

def rollforward(close_year: int) -> pd.DataFrame:
    """Booked reserve roll-forward: opening - paid on prior AYs + prior-year development + new AY = closing.

    Booked reserve = incurred (case + bulk/IBNR) - paid, as filed. The identity holds exactly.
    """
    y = int(close_year)
    df = query(f"""
        SELECT lob, grcode, accident_year, calendar_year, incurred_loss, cum_paid_loss, earned_prem_net
        FROM fact_loss_development
        WHERE calendar_year IN ({y - 1}, {y})
    """).merge(eligible_companies(), on=KEYS)
    df["reserve"] = df["incurred_loss"] - df["cum_paid_loss"]

    prev = df[df.calendar_year == y - 1].set_index(KEYS + ["accident_year"])
    curr = df[df.calendar_year == y].set_index(KEYS + ["accident_year"])
    prior = curr[curr.index.get_level_values("accident_year") < y].join(
        prev[["incurred_loss", "cum_paid_loss", "reserve"]], rsuffix="_prev", how="inner")
    new_ay = curr[curr.index.get_level_values("accident_year") == y]

    g = prior.groupby(level=KEYS)
    out = pd.DataFrame({
        "opening_reserve": g["reserve_prev"].sum(),
        "paid_on_prior_years": (g["cum_paid_loss"].sum() - g["cum_paid_loss_prev"].sum()),
        "prior_year_development": (g["incurred_loss"].sum() - g["incurred_loss_prev"].sum()),
    })
    n = new_ay.groupby(level=KEYS)
    out = out.join(pd.DataFrame({
        "new_ay_reserve": n["reserve"].sum(),
        "new_ay_incurred": n["incurred_loss"].sum(),
        "new_ay_premium": n["earned_prem_net"].sum(),
    }), how="outer").fillna(0).reset_index()
    out["closing_reserve"] = (out.opening_reserve - out.paid_on_prior_years
                              + out.prior_year_development + out.new_ay_reserve)

    out = _with_industry(out, [c for c in out.columns if c not in KEYS])
    out["pyd_pct_opening"] = out.prior_year_development / out.opening_reserve.replace(0, np.nan)
    out["new_ay_loss_ratio"] = out.new_ay_incurred / out.new_ay_premium.replace(0, np.nan)
    out["reserve_change_pct"] = out.closing_reserve / out.opening_reserve.replace(0, np.nan) - 1
    return out.assign(close_year=y)


# --------------------------------------------------------------------------- actual vs expected

def actual_vs_expected(close_year: int) -> pd.DataFrame:
    """Development in the close year vs what the prior year-end chain ladder expected.

    Expected uses the chain ladder fitted at valuation close_year - 1 (no hindsight):
    expected cumulative at the next age = latest x CDF(age) / CDF(age + 1). The oldest accident
    year is excluded: the prior triangle has no factor beyond its last age.
    """
    y = int(close_year)
    res = query(f"""
        SELECT * FROM model_reserve_results
        WHERE valuation_year = {y - 1} AND method = 'chain_ladder' AND level = 'company'
    """)
    if res.empty:
        raise ValueError(f"No model results at valuation {y - 1}; add it to modelling.valuation_years")
    actual = query(f"""
        SELECT lob, grcode, accident_year, cum_paid_loss AS paid, reported_incurred AS incurred
        FROM fact_loss_development WHERE calendar_year = {y}
    """).set_index(KEYS + ["accident_year"])

    rows = []
    for (lob, grcode, value_type), tri in res.groupby(["lob", "grcode", "value_type"]):
        proj = project_triangle(tri, y - 1)
        nxt = proj.merge(tri[["accident_year", "latest"]], on="accident_year")
        nxt = nxt[nxt.development_lag == (y - nxt.accident_year + 1)]       # one year on
        for r in nxt.itertuples():
            rows.append((lob, grcode, value_type, r.accident_year, r.latest, r.value))
    exp = pd.DataFrame(rows, columns=KEYS + ["value_type", "accident_year", "opening_cumulative",
                                             "expected_cumulative"])
    act = actual.stack().rename("actual_cumulative").reset_index().rename(columns={"level_3": "value_type"})
    out = exp.merge(act, on=KEYS + ["accident_year", "value_type"], how="left")
    out["expected_in_year"] = out.expected_cumulative - out.opening_cumulative
    out["actual_in_year"] = out.actual_cumulative - out.opening_cumulative

    sums = ["opening_cumulative", "expected_in_year", "actual_in_year"]
    by_tri = out.groupby(KEYS + ["value_type"], as_index=False)[sums].sum(min_count=1)
    ind = by_tri.groupby(["lob", "value_type"], as_index=False)[sums].sum(min_count=1).assign(grcode=pd.NA)
    tot = pd.concat([by_tri.assign(level="company"), ind.assign(level="industry")], ignore_index=True)
    tot["grcode"] = tot["grcode"].astype("Int64")
    tot["actual_minus_expected"] = tot.actual_in_year - tot.expected_in_year
    tot["ae_ratio"] = tot.actual_in_year / tot.expected_in_year.replace(0, np.nan)
    return tot.assign(close_year=y)


# --------------------------------------------------------------------------- model vs booked

def model_vs_booked(close_year: int, roll: pd.DataFrame) -> pd.DataFrame:
    """Booked closing reserve vs model reserves (paid basis) fitted at the close valuation."""
    y = int(close_year)
    # Industry rows come from the industry triangle model (not a sum of company models)
    m = query(f"""
        SELECT level, lob, grcode, method, SUM(ibnr) AS reserve
        FROM model_reserve_results
        WHERE valuation_year = {y} AND value_type = 'paid'
          AND method IN ('chain_ladder', 'bornhuetter_ferguson', 'cape_cod')
        GROUP BY ALL
    """)
    m["grcode"] = m["grcode"].astype("Int64")
    m = m.pivot_table(index=["level", "lob", "grcode"], columns="method", values="reserve",
                      dropna=False).reset_index()
    m.columns.name = None
    m = m.rename(columns={"chain_ladder": "cl_reserve", "bornhuetter_ferguson": "bf_reserve",
                          "cape_cod": "cc_reserve"})
    out = roll[["level", "lob", "grcode", "closing_reserve"]].rename(columns={"closing_reserve": "booked_reserve"})
    out = out.merge(m, on=["level", "lob", "grcode"], how="left")
    models = out[["cl_reserve", "bf_reserve", "cc_reserve"]]
    out["model_min"], out["model_max"] = models.min(axis=1), models.max(axis=1)
    out["booked_vs_cl_pct"] = out.booked_reserve / out.cl_reserve.replace(0, np.nan) - 1
    return out.assign(close_year=y)


# --------------------------------------------------------------------------- exceptions

def exceptions(roll: pd.DataFrame, ave: pd.DataFrame, mvb: pd.DataFrame,
               anom: pd.DataFrame | None = None) -> pd.DataFrame:
    """Rule-based exceptions, plus anomaly flags if given. Company-level checks apply only above the
    materiality threshold."""
    c = get_settings()["close"]
    material = roll.loc[(roll.level == "industry") | (roll.opening_reserve >= c["materiality_reserve"]),
                        ["level", "lob", "grcode"]]
    rows = []

    def add(rule, severity, r, message, value):
        rows.append(dict(rule=rule, severity=severity, level=r.level, lob=r.lob,
                         grcode=r.grcode, message=message, value=value))

    for r in roll.merge(material).itertuples():
        if r.pyd_pct_opening > c["pyd_high"] or r.pyd_pct_opening > c["pyd_medium"]:
            sev = "high" if r.pyd_pct_opening > c["pyd_high"] else "medium"
            add("ADVERSE_PYD", sev, r, f"Adverse prior-year development of {r.pyd_pct_opening:.1%} of "
                                       f"opening reserve", r.pyd_pct_opening)
        if abs(r.reserve_change_pct) > c["reserve_swing"]:
            add("RESERVE_SWING", "medium", r, f"Booked reserve moved {r.reserve_change_pct:+.1%} in the year",
                r.reserve_change_pct)

    ave_r = ave.merge(material).merge(roll[["level", "lob", "grcode", "opening_reserve"]])
    for r in ave_r.itertuples():
        gap = r.actual_minus_expected
        pct = abs(gap) / r.opening_reserve if r.opening_reserve > 0 else np.nan
        if pd.isna(pct) or abs(gap) < c["ave_min_amount"] or pct < c["ave_pct_reserve"]:
            continue
        # A/E is only meaningful when the expected development itself is material
        ratio_ok = r.expected_in_year >= c["ave_min_amount"] and pd.notna(r.ae_ratio)
        high = pct >= c["ave_high_pct_reserve"] or (ratio_ok and abs(r.ae_ratio - 1) >= c["ave_high"])
        ae_txt = f"A/E {r.ae_ratio:.2f}" if ratio_ok else "A/E not meaningful"
        add(f"AVE_{r.value_type.upper()}", "high" if high else "medium", r,
            f"Actual {r.value_type} development {'above' if gap > 0 else 'below'} expected by "
            f"{abs(gap):,.0f}k ({pct:.1%} of opening reserve; {ae_txt})", gap / r.opening_reserve)

    for r in mvb.merge(material).itertuples():
        if pd.notna(r.model_min) and r.booked_reserve < r.model_min:
            add("BOOKED_BELOW_MODELS", "high", r,
                f"Booked reserve is below all three model indications "
                f"({r.booked_reserve / r.model_min - 1:+.1%} vs the lowest)", r.booked_reserve / r.model_min - 1)

    if anom is not None:
        rows += anomaly_exceptions(anom)
    ex = pd.DataFrame(rows, columns=["rule", "severity", "level", "lob", "grcode", "message", "value"])
    ex["grcode"] = ex["grcode"].astype("Int64")
    ex["exception_id"] = (ex.rule + "-" + ex.lob + "-"
                          + ex.grcode.astype("string").fillna("IND"))
    # Most severe first, industry before company, then largest deviation
    ex["_sev"] = ex.severity.map(SEVERITY_ORDER)
    ex["_lvl"] = ex.level.map({"industry": 0, "company": 1})
    ex["_mag"] = -ex.value.astype(float).abs()
    ex = ex.sort_values(["_sev", "_lvl", "_mag"]).drop(columns=["_sev", "_lvl", "_mag"])
    return ex.reset_index(drop=True)


# --------------------------------------------------------------------------- build & persist

def build_close_pack(close_year: int | None = None) -> dict[str, pd.DataFrame]:
    y = int(close_year or get_settings()["close"]["close_year"])
    roll = rollforward(y)
    ave = actual_vs_expected(y)
    mvb = model_vs_booked(y, roll)
    anom = detect_anomalies(y, roll, ave)
    ex = exceptions(roll, ave, mvb, anom).assign(close_year=y)
    return {"close_rollforward": roll, "close_ave": ave, "close_model_vs_booked": mvb, "close_exceptions": ex,
            "close_anomalies": anom}


def save_close_pack(pack: dict[str, pd.DataFrame]) -> None:
    """Replace this close year's rows in each close_* table (other years are kept)."""
    with get_connection() as con:
        for name, df in pack.items():
            y = int(df["close_year"].iloc[0]) if len(df) else None
            con.register("tmp_df", df)
            exists = con.execute(
                f"SELECT COUNT(*) FROM information_schema.tables WHERE table_name = '{name}'").fetchone()[0]
            if not exists:
                con.execute(f"CREATE TABLE {name} AS SELECT * FROM tmp_df")
            else:
                if y is not None:
                    con.execute(f"DELETE FROM {name} WHERE close_year = {y}")
                con.execute(f"INSERT INTO {name} BY NAME SELECT * FROM tmp_df")
            con.unregister("tmp_df")
