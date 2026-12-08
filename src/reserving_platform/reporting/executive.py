"""Executive summary: a handful of key messages, each with one headline figure and supporting data.

Every message is built by code from the database (no AI), so each figure traces back to a table.
Sentences adapt to the data (released vs strengthened, which line is the watch item, ...), so the
summary stays correct for other close years and other data.

Each builder is a pure function of DataFrames (columns documented per function) -> Message.
"""
from dataclasses import dataclass, field

import pandas as pd

from reserving_platform.config import get_settings
from reserving_platform.database.connection import query
from reserving_platform.reporting.formatting import money, pct, ratio

METHOD_NAMES = {"chain_ladder": "chain ladder", "bornhuetter_ferguson": "Bornhuetter-Ferguson",
                "cape_cod": "Cape Cod", "gradient_boosting": "gradient boosting (ML)",
                "ml_blend": "learned blend (ML)", "deep_triangle": "DeepTriangle (neural net)"}


@dataclass
class Message:
    key: str
    title: str
    figure: str              # the headline number, formatted
    figure_label: str
    text: str                # one or two sentences
    page: str                # dashboard page with the detail
    page_label: str
    data: pd.DataFrame = field(default_factory=pd.DataFrame)   # columns: line, value [, label]
    value_format: str = "pct"                                  # pct | ratio
    reference: float | None = None                             # reference line on the chart
    reference_label: str = ""


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# --------------------------------------------------------------------------- message builders

def reserve_movement(roll: pd.DataFrame, close_year: int) -> Message:
    """roll: industry close_rollforward rows with line, opening_reserve, closing_reserve,
    prior_year_development, pyd_pct_opening."""
    opening, closing = roll.opening_reserve.sum(), roll.closing_reserve.sum()
    pyd = roll.prior_year_development.sum()
    pyd_pct = pyd / opening
    favourable, n = int((roll.prior_year_development < 0).sum()), len(roll)
    direction = "released" if pyd < 0 else "strengthened"
    spread = ("favourable on every line" if favourable == n else "adverse on every line" if favourable == 0
              else f"favourable on {favourable} of {n} lines")
    biggest = roll.loc[roll.pyd_pct_opening.abs().idxmax()]
    return Message(
        key="movement",
        title=f"Reserves {'grew' if closing >= opening else 'fell'} while prior years were {direction}",
        figure=money(closing), figure_label=f"Booked reserve at 31 Dec {close_year}",
        text=(f"Booked reserves moved {pct(closing / opening - 1, True)} to {money(closing)}. Prior-year "
              f"development was {spread}, {'releasing' if pyd < 0 else 'adding'} {money(abs(pyd))} "
              f"({pct(abs(pyd_pct))} of opening reserves); the largest move was {biggest.line} at "
              f"{pct(biggest.pyd_pct_opening, True)}."),
        page="pages/4_Close_Pack.py", page_label="Year-end Reserve Close Pack",
        data=roll[["line"]].assign(value=roll.pyd_pct_opening), reference=0.0)


def reserve_adequacy(adq: pd.DataFrame, valuation_year: int) -> Message:
    """adq: industry mart_reserve_adequacy rows with line, booked_reserve, hindsight_reserve,
    reserve_runoff_pct (> 0 = redundant)."""
    total = (adq.booked_reserve.sum() - adq.hindsight_reserve.sum()) / adq.booked_reserve.sum()
    redundant = adq[adq.reserve_runoff_pct > 0]
    lo, hi = adq.loc[adq.reserve_runoff_pct.idxmin()], adq.loc[adq.reserve_runoff_pct.idxmax()]
    if len(redundant) == len(adq):
        lead = f"In hindsight, {valuation_year} booked reserves were redundant on every line"
    elif len(redundant) == 0:
        lead = f"In hindsight, {valuation_year} booked reserves were deficient on every line"
    else:
        lead = f"In hindsight, {valuation_year} booked reserves were redundant on {len(redundant)} of {len(adq)} lines"
    return Message(
        key="adequacy",
        title="Booked reserves proved " + ("redundant" if total > 0 else "deficient") + " in hindsight",
        figure=pct(abs(total)), figure_label=("Redundancy" if total > 0 else "Deficiency")
        + f" of {valuation_year} booked reserves, all lines",
        text=(f"{lead}, from {pct(lo.reserve_runoff_pct, True)} ({lo.line}) to "
              f"{pct(hi.reserve_runoff_pct, True)} ({hi.line}). Hindsight is the companies' own estimate "
              f"at development year 10."),
        page="pages/3_Reinsurance_and_Financials.py", page_label="Reinsurance & Financial Analytics",
        data=adq[["line"]].assign(value=adq.reserve_runoff_pct), reference=0.0)


def method_performance(bt: pd.DataFrame) -> Message:
    """bt: industry paid mart_backtest_summary rows (all valuations) with line, method, valuation_year,
    reserve_error_pct; Mack excluded."""
    mae = bt.assign(abs_err=bt.reserve_error_pct.abs()).groupby(["line", "method"]).abs_err.mean().unstack()
    best = mae.idxmin(axis=1)
    counts = best.map(METHOD_NAMES).value_counts()
    worst_line, worst_method = mae.stack().idxmax()
    n_val = bt.valuation_year.nunique()
    if counts.iloc[0] == len(best):
        lead = f"{counts.index[0][0].upper() + counts.index[0][1:]} was the most accurate method on every line"
    elif counts.nunique() == 1:
        lead = (f"No single method is best: {_join(list(counts.index))} were each the most accurate on "
                f"{counts.iloc[0]} line{'s' if counts.iloc[0] > 1 else ''}")
    else:
        lead = "No single method is best: the most accurate was " + _join(
            [f"{m} on {n} line{'s' if n > 1 else ''}" for m, n in counts.items()])
    return Message(
        key="methods",
        title="Choose the reserving method line by line",
        figure=pct(mae.loc[worst_line, worst_method]),
        figure_label=f"Average error of {METHOD_NAMES[worst_method]} on {worst_line}",
        text=(f"{lead}, averaged over {n_val} year-end valuations. The largest average error was "
              f"{METHOD_NAMES[worst_method]} on {worst_line} at {pct(mae.loc[worst_line, worst_method])}."),
        page="pages/2_Backtest.py", page_label="Method Backtest",
        data=pd.DataFrame({"line": best.index, "value": mae.min(axis=1).values,
                           "label": best.map(METHOD_NAMES).values}))


def uncertainty(cov: pd.DataFrame) -> Message:
    """cov: industry paid mart_mack_coverage rows with line, coverage_90, n_triangles."""
    overall = (cov.coverage_90 * cov.n_triangles).sum() / cov.n_triangles.sum()
    by_line = (cov.assign(w=cov.coverage_90 * cov.n_triangles).groupby("line")[["w", "n_triangles"]].sum())
    by_line["value"] = by_line.w / by_line.n_triangles
    verdict = ("too narrow" if overall < 0.8 else "about right" if overall <= 0.95 else "too wide")
    return Message(
        key="uncertainty",
        title=f"Statistical reserve ranges are {verdict}",
        figure=pct(overall), figure_label="Actual outcomes inside Mack's 90% range",
        text=(f"Across all backtest valuations, the actual reserve fell inside Mack's 90% range "
              f"{pct(overall)} of the time against a 90% target"
              + (", so reported ranges understate the real uncertainty." if overall < 0.8 else ".")),
        page="pages/2_Backtest.py", page_label="Method Backtest",
        data=by_line.reset_index()[["line", "value"]], reference=0.9, reference_label="90% target")


def watch_item(ave: pd.DataFrame, roll: pd.DataFrame, exceptions: pd.DataFrame, close_year: int) -> Message:
    """ave: industry close_ave rows (line, value_type, ae_ratio); roll as in reserve_movement;
    exceptions: close_exceptions rows (severity)."""
    a = ave.assign(dev=(ave.ae_ratio - 1).abs())
    top = a.loc[a.dev.idxmax()]
    line = top.line
    both = a[a.line == line].set_index("value_type").ae_ratio
    pyd = roll.set_index("line").loc[line, "pyd_pct_opening"]
    faster = top.ae_ratio > 1
    contrast = ""
    if faster and pyd < 0:
        contrast = (f", even though its booked prior-year reserves were released ({pct(pyd, True)}): "
                    f"check whether case reserves are being strengthened while IBNR is released")
    elif not faster and pyd > 0:
        contrast = f", even though its booked prior-year reserves were strengthened ({pct(pyd, True)})"
    n_high = int((exceptions.severity == "high").sum())
    return Message(
        key="watch",
        title=f"Watch item: {line} claims developed {'faster' if faster else 'slower'} than expected",
        figure=ratio(top.ae_ratio), figure_label=f"{line}: actual / expected {top.value_type} development, "
                                                 f"{close_year}",
        text=(f"In {close_year}, {line} paid development was {ratio(both.get('paid'))} and incurred "
              f"{ratio(both.get('incurred'))} times what the prior year's chain ladder expected{contrast}. "
              f"The close raised {n_high} high-severity exceptions in total."),
        page="pages/4_Close_Pack.py", page_label="Year-end Reserve Close Pack",
        data=a[a.value_type == top.value_type][["line", "ae_ratio"]].rename(columns={"ae_ratio": "value"}),
        value_format="ratio", reference=1.0, reference_label="As expected")


def reinsurance(ri: pd.DataFrame) -> Message:
    """ri: per line: line, direct, ceded (earned premium, all accident years)."""
    ri = ri.assign(value=ri.ceded / ri.direct)
    lo, hi = ri.loc[ri.value.idxmin()], ri.loc[ri.value.idxmax()]
    overall = ri.ceded.sum() / ri.direct.sum()
    return Message(
        key="reinsurance",
        title="Reinsurance use varies widely by line",
        figure=pct(overall), figure_label="Share of premium ceded to reinsurers, all lines",
        text=(f"Cession rates range from {pct(lo.value)} ({lo.line}) to {pct(hi.value)} ({hi.line}). "
              f"Losses in the data are net of reinsurance, so its effect on claims cannot be measured "
              f"directly."),
        page="pages/3_Reinsurance_and_Financials.py", page_label="Reinsurance & Financial Analytics",
        data=ri[["line", "value"]])


# --------------------------------------------------------------------------- assembly

def load_inputs(close_year: int | None = None) -> dict[str, pd.DataFrame]:
    """Industry-level inputs for every message. Close-pack inputs are empty if no close pack exists."""
    s = get_settings()
    y = int(close_year or s["close"]["close_year"])
    names = "JOIN dim_line_of_business d USING (lob)"

    def close_table(sql: str) -> pd.DataFrame:
        try:
            return query(sql)
        except Exception:    # close pack not built yet
            return pd.DataFrame()

    return {
        "close_year": y,
        "valuation_year": int(s["etl"]["valuation_year"]),
        "roll": close_table(f"SELECT d.lob_name AS line, r.* FROM close_rollforward r {names} "
                            f"WHERE close_year = {y} AND level = 'industry'"),
        "ave": close_table(f"SELECT d.lob_name AS line, a.* FROM close_ave a {names} "
                           f"WHERE close_year = {y} AND level = 'industry'"),
        "exceptions": close_table(f"SELECT * FROM close_exceptions WHERE close_year = {y}"),
        "adequacy": query(f"SELECT d.lob_name AS line, a.* FROM mart_reserve_adequacy a {names} "
                          f"WHERE level = 'industry'"),
        "backtest": query(f"SELECT d.lob_name AS line, b.* FROM mart_backtest_summary b {names} "
                          f"WHERE level = 'industry' AND value_type = 'paid' AND method != 'mack'"),
        "coverage": query(f"SELECT d.lob_name AS line, c.* FROM mart_mack_coverage c {names} "
                          f"WHERE level = 'industry' AND value_type = 'paid'"),
        "reinsurance": query(f"""SELECT d.lob_name AS line, SUM(earned_prem_direct) AS direct,
                                 SUM(earned_prem_ceded) AS ceded FROM mart_reinsurance r {names} GROUP BY 1"""),
    }


def key_messages(inputs: dict) -> list[Message]:
    msgs = []
    has_close = not inputs["roll"].empty
    if has_close:
        msgs.append(reserve_movement(inputs["roll"], inputs["close_year"]))
    msgs += [reserve_adequacy(inputs["adequacy"], inputs["valuation_year"]),
             method_performance(inputs["backtest"]),
             uncertainty(inputs["coverage"])]
    if has_close and not inputs["ave"].empty:
        msgs.append(watch_item(inputs["ave"], inputs["roll"], inputs["exceptions"], inputs["close_year"]))
    msgs.append(reinsurance(inputs["reinsurance"]))
    return msgs


def headline_figures(inputs: dict) -> list[tuple[str, str, str | None]]:
    """(label, value, delta) for the KPI strip."""
    out = []
    roll, adq = inputs["roll"], inputs["adequacy"]
    if not roll.empty:
        opening, closing = roll.opening_reserve.sum(), roll.closing_reserve.sum()
        pyd = roll.prior_year_development.sum()
        out.append(("Booked reserve", money(closing), f"{pct(closing / opening - 1, True)} in the year"))
        out.append(("Prior-year development", money(pyd), f"{pct(pyd / opening, True)} of opening"))
    redundancy = (adq.booked_reserve.sum() - adq.hindsight_reserve.sum()) / adq.booked_reserve.sum()
    out.append(("Hindsight redundancy", pct(redundancy), None))
    if not inputs["exceptions"].empty:
        out.append(("High-severity exceptions", str(int((inputs["exceptions"].severity == "high").sum())), None))
    return out


def to_markdown(messages: list[Message], figures: list, close_year: int, commentary: str = "") -> str:
    lines = [f"# Executive summary - reserving, year-end {close_year}", ""]
    lines += [f"- **{label}:** {value}" + (f" ({delta})" if delta else "") for label, value, delta in figures]
    lines.append("")
    for i, m in enumerate(messages, 1):
        lines += [f"## {i}. {m.title}", "", f"**{m.figure}** - {m.figure_label}", "", m.text, ""]
    if commentary:
        lines += ["## Approved close commentary", "", commentary, ""]
    lines.append("Source: CAS Loss Reserving Database (NAIC Schedule P); amounts in USD, net of reinsurance.")
    return "\n".join(lines)
