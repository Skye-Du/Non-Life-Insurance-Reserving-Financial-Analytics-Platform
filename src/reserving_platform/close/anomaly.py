"""Anomaly detection at the year-end close: companies whose movements in the year are unusual.

The close rules (close/pack.py) test one measure at a time against a fixed threshold. This looks at a
company's movements together and asks how unusual the combination is compared with the other companies
in the same line. Examples are a shift in the paid-to-incurred ratio plus an IBNR release, or a premium
jump plus a low new-year loss ratio. It uses an Isolation Forest, an unsupervised model that isolates rare
points with random splits; it needs no labelled "bad" companies.

Features (one row per company and line, all known at the close):
    pyd_pct_opening         prior-year development / opening booked reserve
    reserve_change_pct      closing / opening booked reserve - 1
    ave_paid_gap            (actual - expected paid development in the year) / opening reserve
    ave_incurred_gap        the same for reported incurred
    paid_to_incurred_shift  median change, at the same development age, in paid / reported incurred from
                            the prior diagonal to this one (faster settlement or weaker case reserves)
    ibnr_share_shift        change in bulk IBNR as a share of the booked reserve
    new_ay_lr_shift         new accident year booked loss ratio at lag 1 - the company's average at lag 1
    premium_change          earned premium, new vs previous accident year
    negative_paid           share of accident years whose cumulative paid fell in the year (data quality)

Each feature becomes a robust z-score within its line ((x - median) / (1.4826 x MAD)), so lines with
different volatility are comparable and one model covers all of them. The forest is fitted on every
eligible company; only companies above the close materiality threshold are ranked and flagged. The
features with the largest |z| explain each flag in plain words.
"""
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from reserving_platform.config import get_settings
from reserving_platform.database.connection import query
from reserving_platform.modelling.triangles import eligible_companies

KEYS = ["lob", "grcode"]
# feature -> (label, format, minimum scale). Formats: pct = percentage, pts = change in a ratio
# (percentage points), share. The minimum scale stops tiny moves counting as extreme in lines where
# almost every company is identical: a move must be several times this size to score highly.
FEATURES = {
    "pyd_pct_opening": ("Prior-year development", "pct", 0.02),
    "reserve_change_pct": ("Change in booked reserve", "pct", 0.05),
    "ave_paid_gap": ("Paid development vs expected", "pct", 0.02),
    "ave_incurred_gap": ("Incurred development vs expected", "pct", 0.02),
    "paid_to_incurred_shift": ("Paid-to-incurred ratio shift", "pts", 0.02),
    "ibnr_share_shift": ("IBNR share of reserve shift", "pts", 0.02),
    "new_ay_lr_shift": ("New accident year loss ratio vs company's usual", "pts", 0.05),
    "premium_change": ("Premium change", "pct", 0.05),
    "negative_paid": ("Accident years with paid going down", "share", 0.10),
}
DEFAULTS = {"share_flagged": 0.05, "min_abs_z": 2.0, "max_drivers": 3, "n_estimators": 300}


def _cfg() -> dict:
    return {**DEFAULTS, **get_settings()["close"].get("anomaly", {})}


def _safe_div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.asarray(a, float) / np.asarray(b, float)
    return np.where(np.isfinite(out), out, np.nan)


# --------------------------------------------------------------------------- features

def triangle_features(df: pd.DataFrame, close_year: int) -> pd.DataFrame:
    """Features computed from the cells themselves. df: fact rows with calendar_year <= close_year."""
    y = int(close_year)
    diag, prev = df[df.calendar_year == y], df[df.calendar_year == y - 1]
    out = pd.DataFrame(index=pd.MultiIndex.from_frame(df[KEYS].drop_duplicates()))

    # paid-to-incurred at the same development age, this diagonal vs the previous one
    def pti(d):
        return d.assign(pti=_safe_div(d.cum_paid_loss, d.reported_incurred.where(d.reported_incurred > 0)))
    m = pti(diag).merge(pti(prev), on=[*KEYS, "development_lag"], suffixes=("", "_prev"))
    out["paid_to_incurred_shift"] = (m.pti - m.pti_prev).groupby([m.lob, m.grcode]).median()

    def ibnr_share(d):
        g = d.assign(reserve=d.incurred_loss - d.cum_paid_loss).groupby(KEYS)[["bulk_ibnr", "reserve"]].sum()
        return pd.Series(_safe_div(g.bulk_ibnr, g.reserve.where(g.reserve > 0)), index=g.index)
    out["ibnr_share_shift"] = ibnr_share(diag) - ibnr_share(prev)

    lag1 = df[df.development_lag == 1]
    new = lag1[lag1.accident_year == y].set_index(KEYS)
    old = lag1[lag1.accident_year < y].groupby(KEYS)[["incurred_loss", "earned_prem_net"]].sum()
    new_lr = pd.Series(_safe_div(new.incurred_loss, new.earned_prem_net.where(new.earned_prem_net > 0)),
                       index=new.index)
    old_lr = pd.Series(_safe_div(old.incurred_loss, old.earned_prem_net.where(old.earned_prem_net > 0)),
                       index=old.index)
    prem_prev = lag1[lag1.accident_year == y - 1].set_index(KEYS).earned_prem_net
    out["premium_change"] = pd.Series(_safe_div(new.earned_prem_net, prem_prev.reindex(new.index).where(
        lambda p: p > 0)), index=new.index) - 1
    # A loss ratio on a sliver of premium is meaningless (the premium change already captures it)
    out["new_ay_lr_shift"] = (new_lr - old_lr).where(out.premium_change.reindex(new.index) > -0.9)

    same_ay = diag.merge(prev, on=[*KEYS, "accident_year"], suffixes=("", "_prev"))
    out["negative_paid"] = (same_ay.cum_paid_loss < same_ay.cum_paid_loss_prev).groupby(
        [same_ay.lob, same_ay.grcode]).mean()
    return out


def close_features(close_year: int, roll: pd.DataFrame, ave: pd.DataFrame) -> pd.DataFrame:
    """All features per company: from the roll-forward, actual vs expected and the triangle cells."""
    y = int(close_year)
    df = query(f"""
        SELECT lob, grcode, accident_year, development_lag, calendar_year, cum_paid_loss, reported_incurred,
               bulk_ibnr, incurred_loss, earned_prem_net
        FROM fact_loss_development WHERE calendar_year <= {y}
    """).merge(eligible_companies(), on=KEYS)
    company = roll[roll.level == "company"].assign(grcode=lambda d: d.grcode.astype(int)).set_index(KEYS)
    feats = company[["opening_reserve", "pyd_pct_opening", "reserve_change_pct"]].copy()
    a = ave[ave.level == "company"].assign(grcode=lambda d: d.grcode.astype(int))
    gap = a.pivot_table(index=KEYS, columns="value_type", values="actual_minus_expected")
    opening = feats.opening_reserve.where(feats.opening_reserve > 0)
    for vt in ("paid", "incurred"):
        feats[f"ave_{vt}_gap"] = _safe_div(gap[vt].reindex(feats.index), opening) if vt in gap else np.nan
    feats = feats.join(triangle_features(df, y))
    return feats.replace([np.inf, -np.inf], np.nan).reset_index()


def robust_z(X: pd.DataFrame, groups: pd.Series, min_scale: dict | None = None) -> pd.DataFrame:
    """(x - line median) / max(1.4826 x line MAD, min_scale), clipped to +-10; missing values score 0.

    The MAD is the robust equivalent of a standard deviation: a handful of extreme companies do not
    inflate it, so they still stand out.
    """
    med = X.groupby(groups).transform("median")
    scale = (X - med).abs().groupby(groups).transform("median") * 1.4826
    floor = pd.Series(min_scale or {}, dtype=float).reindex(X.columns).fillna(1e-9)
    scale = scale.clip(lower=floor, axis=1)
    return ((X - med) / scale).clip(-10, 10).fillna(0)


# --------------------------------------------------------------------------- detection

def fmt(value: float, kind: str) -> str:
    if pd.isna(value):
        return "n/a"
    return {"pct": f"{value:+.1%}", "pts": f"{value * 100:+.1f} pts", "share": f"{value:.0%}"}[kind]


def explain(row: pd.Series, medians: pd.Series, min_abs_z: float, max_drivers: int) -> str:
    """Plain-English drivers: the features furthest from the line's typical company."""
    z = pd.Series({f: row[f"z_{f}"] for f in FEATURES})
    top = z.abs().sort_values(ascending=False)
    parts = []
    for f in top.index[:max_drivers]:
        if top[f] < min_abs_z:
            break
        label, kind, _ = FEATURES[f]
        parts.append(f"{label} {fmt(row[f], kind)} (line typical {fmt(medians[f], kind)})")
    return "; ".join(parts) or "Unusual combination of small movements"


def detect_anomalies(close_year: int, roll: pd.DataFrame, ave: pd.DataFrame) -> pd.DataFrame:
    """Score every eligible company; rank and flag the most unusual material ones.

    Returns one row per company: features, z_<feature>, anomaly_score (higher = more unusual), material,
    rank (among material companies), flagged and drivers.
    """
    feats = close_features(close_year, roll, ave)
    return score_companies(feats, get_settings()["close"]["materiality_reserve"], _cfg()).assign(
        close_year=int(close_year))


def score_companies(feats: pd.DataFrame, materiality: float, cfg: dict) -> pd.DataFrame:
    """Isolation Forest scores, ranks, flags and drivers for a feature table (lob, grcode,
    opening_reserve and the FEATURES columns)."""
    cfg = {**DEFAULTS, **cfg}
    cols = list(FEATURES)
    Z = robust_z(feats[cols], feats.lob, {f: v[2] for f, v in FEATURES.items()}).add_prefix("z_")
    forest = IsolationForest(n_estimators=cfg["n_estimators"], random_state=0).fit(Z.to_numpy())
    out = pd.concat([feats, Z], axis=1)
    out["anomaly_score"] = -forest.score_samples(Z.to_numpy())
    out["material"] = out.opening_reserve >= materiality
    out["rank"] = out.anomaly_score.where(out.material).rank(ascending=False, method="first").astype("Int64")
    n_flag = math.ceil(cfg["share_flagged"] * out.material.sum())
    out["flagged"] = out["rank"].le(n_flag).fillna(False).astype(bool)
    medians = feats.groupby("lob")[cols].median()
    out["drivers"] = [explain(r, medians.loc[r.lob], cfg["min_abs_z"], cfg["max_drivers"]) if r.flagged else ""
                      for _, r in out.iterrows()]
    out["n_material"] = int(out.material.sum())
    return out.sort_values("anomaly_score", ascending=False).reset_index(drop=True)


def anomaly_exceptions(anom: pd.DataFrame) -> list[dict]:
    """Close-pack exception rows (rule ANOMALY, medium severity) for the flagged companies."""
    return [dict(rule="ANOMALY", severity="medium", level="company", lob=r.lob, grcode=r.grcode,
                 message=f"Unusual pattern of movements (anomaly rank {r.rank} of {r.n_material}): {r.drivers}",
                 value=r.anomaly_score)
            for r in anom[anom.flagged].itertuples()]


# --------------------------------------------------------------------------- hindsight check

def hindsight_check(close_years: list[int]) -> pd.DataFrame:
    """Did flagged companies' reserves turn out worse? Uses hindsight, so it is a check, not an input.

    For each close year y, material companies' booked reserve at y is compared with the hindsight
    reserve (booked incurred at development year 10 - paid at y, same accident years). Reports the
    median |run-off| and the share with run-off beyond 20% of the booked reserve, for companies flagged
    by the anomaly model, companies with a high-severity rule exception, and all other material companies.
    """
    from reserving_platform.close.pack import build_close_pack

    rows = []
    for y in close_years:
        pack = build_close_pack(y)
        anom, ex = pack["close_anomalies"], pack["close_exceptions"]
        h = query(f"""
            SELECT lob, grcode,
                   SUM(CASE WHEN calendar_year = {y} THEN incurred_loss - cum_paid_loss END) AS booked,
                   SUM(CASE WHEN development_lag = 10 THEN incurred_loss END)
                   - SUM(CASE WHEN calendar_year = {y} THEN cum_paid_loss END) AS hindsight
            FROM fact_loss_development WHERE accident_year <= {y} GROUP BY ALL
        """)
        h["runoff_pct"] = (h.booked - h.hindsight) / h.booked.where(h.booked > 0)
        mat = anom[anom.material][[*KEYS, "flagged"]].merge(h, on=KEYS)
        rule_high = ex[(ex.level == "company") & (ex.severity == "high") & (ex.rule != "ANOMALY")]
        mat["rule_high"] = mat.set_index(KEYS).index.isin(
            pd.MultiIndex.from_frame(rule_high[KEYS].astype({"grcode": int}).drop_duplicates()))
        groups = {"Flagged by anomaly model": mat.flagged,
                  "High-severity rule exception": mat.rule_high,
                  "Neither": ~mat.flagged & ~mat.rule_high}
        for name, mask in groups.items():
            d = mat[mask].runoff_pct.dropna()
            rows.append(dict(close_year=y, group=name, n_companies=len(d),
                             n_not_caught_by_rules=int((mask & ~mat.rule_high).sum()) if name.startswith("Flag")
                             else None,
                             median_abs_runoff=d.abs().median(), share_runoff_over_20=(d.abs() > 0.2).mean()))
    return pd.DataFrame(rows)
