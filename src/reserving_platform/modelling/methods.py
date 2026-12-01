"""Reserving methods. Each returns a tidy DataFrame of results by origin period."""
import chainladder as cl
import pandas as pd


def chain_ladder(tri: cl.Triangle) -> pd.DataFrame:
    model = cl.Chainladder().fit(tri)
    return _summary(tri, model, "chain_ladder")


def mack(tri: cl.Triangle) -> pd.DataFrame:
    model = cl.MackChainladder().fit(tri)
    out = _summary(tri, model, "mack")
    out["std_error"] = model.mack_std_err_.sum("development").to_frame().values.ravel()
    return out


def bornhuetter_ferguson(tri: cl.Triangle, exposure: cl.Triangle, apriori: float) -> pd.DataFrame:
    """`exposure` = earned premium triangle, `apriori` = expected loss ratio."""
    model = cl.BornhuetterFerguson(apriori=apriori).fit(tri, sample_weight=exposure)
    return _summary(tri, model, "bornhuetter_ferguson")


def _summary(tri: cl.Triangle, model, method: str) -> pd.DataFrame:
    latest = tri.latest_diagonal.to_frame().iloc[:, 0]
    ultimate = model.ultimate_.to_frame().iloc[:, 0]
    return pd.DataFrame({
        "origin": latest.index.year,
        "method": method,
        "latest": latest.values,
        "ultimate": ultimate.values,
        "ibnr": (ultimate - latest).values,
    })
