"""Reserving methods. Each returns a long DataFrame: one row per (index, accident_year)."""
import chainladder as cl
import pandas as pd

from reserving_platform.modelling.triangles import per_origin_frame


def chain_ladder(losses: cl.Triangle) -> pd.DataFrame:
    """Volume-weighted chain ladder with Mack (1993) standard errors."""
    model = cl.MackChainladder().fit(losses)
    out = _summary(losses, model.ultimate_, "chain_ladder")
    se = per_origin_frame(model.mack_std_err_, "std_err")
    out = out.merge(se, on=[c for c in se.columns if c != "std_err"])
    # Zero losses to date -> chain ladder ultimate is zero too
    zero = out["latest"] == 0
    out.loc[zero, ["ultimate", "ibnr", "std_err"]] = out.loc[zero, ["ultimate", "ibnr", "std_err"]].fillna(0)
    return out


def cape_cod(losses: cl.Triangle, premium: cl.Triangle) -> pd.DataFrame:
    """Cape Cod (Stanard-Buhlmann): expected loss ratio estimated from the data, weighted by premium."""
    model = cl.CapeCod().fit(losses, sample_weight=premium.latest_diagonal)
    out = _summary(losses, model.ultimate_, "cape_cod")
    out["std_err"] = float("nan")
    return out


def _summary(losses: cl.Triangle, ultimate: cl.Triangle, method: str) -> pd.DataFrame:
    latest = per_origin_frame(losses.latest_diagonal, "latest")
    ult = per_origin_frame(ultimate, "ultimate")
    keys = [c for c in latest.columns if c != "latest"]
    out = latest.merge(ult, on=keys)
    # chainladder stores zero cells as NaN; zero losses to date is a real value
    out["latest"] = out["latest"].fillna(0)
    out["ibnr"] = out["ultimate"] - out["latest"]
    out["method"] = method
    return out[keys + ["method", "latest", "ultimate", "ibnr"]]


def run_all(tri: cl.Triangle, value_types: list[str]) -> pd.DataFrame:
    """Run every method on every value type (paid / incurred) for a triangle."""
    frames = []
    for value in value_types:
        losses = tri[value]
        for res in (chain_ladder(losses), cape_cod(losses, tri["premium"])):
            frames.append(res.assign(value_type=value))
    return pd.concat(frames, ignore_index=True)
