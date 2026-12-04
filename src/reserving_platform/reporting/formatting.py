"""Number formatting shared by the close commentary, the executive summary and the dashboard."""
import pandas as pd


def money(k: float) -> str:
    """USD thousands -> $2.42bn / $412.3m / $950k."""
    if k is None or pd.isna(k):
        return "n/a"
    sign, a = ("-" if k < 0 else ""), abs(k)
    if a >= 1e6:
        return f"{sign}${a / 1e6:,.2f}bn"
    if a >= 1e3:
        return f"{sign}${a / 1e3:,.1f}m"
    return f"{sign}${a:,.0f}k"


def pct(x: float, signed: bool = False) -> str:
    return "n/a" if x is None or pd.isna(x) else (f"{x:+.1%}" if signed else f"{x:.1%}")


def ratio(x: float) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:.2f}"
