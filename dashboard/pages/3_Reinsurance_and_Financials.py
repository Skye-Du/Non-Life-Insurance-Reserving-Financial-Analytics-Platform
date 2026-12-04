"""Financial performance, reserve adequacy and reinsurance analytics."""
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from reserving_platform.reporting import kpis

from common import CATEGORICAL, COLORS, LABELS, PLOT_LAYOUT, feedback_form, money, page_help, select_company, select_lob

st.set_page_config(page_title="Reinsurance & Financials", layout="wide")
st.title("Reinsurance & Financial Analytics")
page_help("Reinsurance & Financial Analytics")
feedback_form("Reinsurance & Financial Analytics")

lob, lob_name = select_lob()
grcode = select_company(lob)
valuation = kpis.current_valuation()
who = lob_name if grcode is None else f"{lob_name}, company {grcode}"
st.caption(f"Accident years 1998-{valuation}, valued at 31 Dec {valuation}. Losses are net of reinsurance "
           "and include defence & cost containment. Amounts in USD thousands. 'Hindsight' = the company's own "
           "booked ultimate re-estimated at development lag 10.")



def round_half_up(v: float, places: int = 2) -> float:
    """7.125 -> 7.13 (plain formatting gives 7.12 because of floating-point error)."""
    return float(Decimal(str(v)).quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP))


def usd_m(v: float) -> str:
    """$7.13m; negatives as -$1.10m."""
    v = round_half_up(v)
    return f"{'-' if v < 0 else ''}${abs(v):,.2f}m"


def md_usd_m(v: float) -> str:
    # for Markdown text (captions, help): escape "$" so it is not read as LaTeX
    return usd_m(v).replace("$", r"\$")



fin, adequacy, reins, scenario = st.tabs(
    ["Financial performance", "Reserve adequacy", "Reinsurance", "Scenario analysis"])

# --------------------------------------------------------------------------- financial performance
with fin:
    s = kpis.financial_summary(lob, grcode)
    c = st.columns(4)
    c[0].metric("Net earned premium", money(s.earned_prem_net))
    c[1].metric("Booked ultimate loss ratio", f"{s.booked_ulr:.1%}", help=f"As booked at {valuation}")
    c[2].metric("Hindsight loss ratio", f"{s.hindsight_ulr:.1%}",
                delta=f"{s.hindsight_ulr - s.booked_ulr:+.1%} vs booked", delta_color="inverse")
    c[3].metric("Booked reserve / premium", f"{s.reserve_to_premium:.2f}x")

    lr = kpis.loss_ratios_by_accident_year(lob, grcode)
    fig = go.Figure()
    for col, name, color, dash in (("booked_lr", f"Booked at {valuation}", COLORS["booked"], "solid"),
                                   ("cl_lr", "Chain ladder (paid)", COLORS["chain_ladder"], "solid"),
                                   ("hindsight_lr", "Hindsight (lag 10)", COLORS["actual"], "dot")):
        fig.add_scatter(x=lr.accident_year, y=lr[col], name=name, mode="lines+markers",
                        line=dict(color=color, width=2, dash=dash), marker=dict(size=8), hovertemplate="%{y:.1%}")
    fig.update_layout(yaxis_tickformat=".0%", xaxis_title="Accident year", xaxis_dtick=1, **PLOT_LAYOUT)
    st.subheader(f"Ultimate loss ratio by accident year - {who}")
    st.plotly_chart(fig, width="stretch")

    cy = kpis.calendar_year_results(lob, grcode)
    fig = go.Figure()
    fig.add_bar(x=cy.calendar_year, y=cy.pyd_pct_premium, name="Prior-year development",
                marker_color=COLORS["chain_ladder"], hovertemplate="%{y:.1%} of premium")
    fig.add_hline(y=0, line_color=COLORS["target"], line_width=1)
    fig.update_layout(yaxis_tickformat=".0%", xaxis_title="Calendar year", xaxis_dtick=1,
                      showlegend=False, **PLOT_LAYOUT)
    st.subheader("Prior-year reserve development by calendar year")
    st.caption("Change during the year in booked incurred (case + IBNR) on earlier accident years, as a share "
               "of earned premium. Above zero = adverse (reserves strengthened); below = favourable (released). "
               "Only accident years from 1998 are in the data, so early years show little prior-year activity.")
    st.plotly_chart(fig, width="stretch")

    with st.expander("Calendar-year table"):
        st.dataframe(cy.style.format({c: "{:,.0f}" for c in cy.columns if c not in
                                      ("calendar_year", "calendar_year_lr", "pyd_pct_premium")}
                                     | {"calendar_year_lr": "{:.1%}", "pyd_pct_premium": "{:+.1%}"}),
                     width="stretch", hide_index=True)

# --------------------------------------------------------------------------- reserve adequacy
with adequacy:
    ind = kpis.reserve_adequacy("industry")
    fig = go.Figure()
    for col, name, color in (("booked_reserve", f"Booked at {valuation}", COLORS["booked"]),
                             ("cl_reserve", LABELS["chain_ladder"], COLORS["chain_ladder"]),
                             ("bf_reserve", LABELS["bornhuetter_ferguson"], COLORS["bornhuetter_ferguson"]),
                             ("cc_reserve", LABELS["cape_cod"], COLORS["cape_cod"])):
        fig.add_bar(y=ind.lob_name, x=ind[col] / ind.hindsight_reserve, name=name, orientation="h",
                    marker_color=color, hovertemplate="%{x:.0%} of hindsight")
    fig.add_vline(x=1, line_color=COLORS["actual"], line_width=1.5, line_dash="dot",
                  annotation_text="Hindsight", annotation_position="top")
    fig.update_layout(barmode="group", bargap=0.25, xaxis_tickformat=".0%",
                      **{**PLOT_LAYOUT, "hovermode": "y unified"})
    st.subheader(f"Reserve at {valuation} as a share of the hindsight reserve - all lines, industry")
    st.caption("100% = the reserve that proved necessary in hindsight. Booked reserves cover development to "
               "ultimate; the models project to lag 10 with no tail factor, so they sit low on long-tailed lines.")
    st.plotly_chart(fig, width="stretch")

    co = kpis.reserve_adequacy("company", lob)
    co = co[co.booked_reserve > 0]
    runoff = co.reserve_runoff_pct.clip(-1, 1)
    fig = go.Figure()
    fig.add_histogram(x=runoff, xbins=dict(start=-1, end=1.0001, size=0.1),
                      marker=dict(color=COLORS["booked"], line=dict(color="white", width=2)),
                      hovertemplate="%{x}: %{y} companies<extra></extra>")
    fig.add_vline(x=0, line_color=COLORS["target"], line_width=1)
    fig.update_layout(xaxis_tickformat=".0%", xaxis_title="Reserve run-off: (booked - hindsight) / booked",
                      yaxis_title="Companies", showlegend=False, **{**PLOT_LAYOUT, "hovermode": "closest"})
    share = (co.reserve_runoff > 0).mean()
    st.subheader(f"Company reserve run-off - {lob_name}")
    st.caption(f"{len(co)} companies; {share:.0%} were redundant (booked more than hindsight needed). "
               "Values beyond ±100% are shown at the edge.")
    st.plotly_chart(fig, width="stretch")

    with st.expander("Table view"):
        cols = ["lob_name", "earned_prem_net", "booked_reserve", "hindsight_reserve", "cl_reserve", "bf_reserve",
                "cc_reserve", "reserve_runoff_pct", "booked_ulr", "hindsight_ulr", "cl_ulr", "bf_ulr", "cc_ulr"]
        pct = [c for c in cols if c.endswith(("_pct", "_ulr"))]
        st.dataframe(ind[cols].style.format({c: "{:,.0f}" for c in cols[1:] if c not in pct}
                                            | {c: "{:.1%}" for c in pct}), width="stretch", hide_index=True)

# --------------------------------------------------------------------------- reinsurance
with reins:
    ri = kpis.reinsurance_by_accident_year(lob, grcode)
    c = st.columns(4)
    c[0].metric("Direct & assumed premium", money(ri.direct.sum()))
    c[1].metric("Ceded premium", money(ri.ceded.sum()))
    c[2].metric("Cession rate", f"{ri.ceded.sum() / ri.direct.sum():.1%}" if ri.direct.sum() else "n/a")
    c[3].metric("Flagged premium rows", int(ri.n_flagged.sum()),
                help="Negative ceded premium, or direct differs from ceded + net.")

    fig = go.Figure()
    fig.add_bar(x=ri.accident_year, y=ri.net, name="Net", marker_color=CATEGORICAL[0], hovertemplate="%{y:,.0f}")
    fig.add_bar(x=ri.accident_year, y=ri.ceded, name="Ceded", marker_color=CATEGORICAL[1],
                marker_line=dict(color="white", width=2), hovertemplate="%{y:,.0f}")
    fig.update_layout(barmode="stack", bargap=0.3, xaxis_title="Accident year", xaxis_dtick=1,
                      yaxis_title="Earned premium (USD 000s)", **PLOT_LAYOUT)
    st.subheader(f"Earned premium: net and ceded - {who}")
    st.plotly_chart(fig, width="stretch")

    cr = kpis.cession_rate_by_line()
    fig = go.Figure()
    for color, (name, d) in zip(CATEGORICAL, cr.groupby("lob_name"), strict=False):
        fig.add_scatter(x=d.accident_year, y=d.cession_rate, name=name, mode="lines+markers",
                        line=dict(color=color, width=2), marker=dict(size=8), hovertemplate="%{y:.1%}")
    fig.update_layout(yaxis_tickformat=".0%", xaxis_title="Accident year", xaxis_dtick=1, **PLOT_LAYOUT)
    st.subheader("Cession rate by line (all companies in the data)")
    st.plotly_chart(fig, width="stretch")

    vol = kpis.reinsurance_vs_volatility(lob).dropna(subset=["cession_rate", "net_lr_volatility"])
    vol = vol[vol.cession_rate.between(0, 1)]
    corr = np.corrcoef(vol.cession_rate, vol.net_lr_volatility)[0, 1] if len(vol) > 2 else np.nan
    fig = go.Figure()
    fig.add_scatter(x=vol.cession_rate, y=vol.net_lr_volatility, mode="markers",
                    marker=dict(size=9, color=CATEGORICAL[0], opacity=0.75, line=dict(color="white", width=1.5)),
                    customdata=vol[["company_name", "net_lr"]], showlegend=False,
                    hovertemplate="%{customdata[0]}<br>Cession rate %{x:.1%}<br>"
                                  "Net LR volatility %{y:.1%}<br>Average net LR %{customdata[1]:.1%}<extra></extra>")
    fig.update_layout(xaxis_tickformat=".0%", yaxis_tickformat=".0%", xaxis_title="Cession rate",
                      yaxis_title="Std dev of net loss ratio across accident years",
                      **{**PLOT_LAYOUT, "hovermode": "closest"})
    st.subheader(f"Does reinsurance stabilise net results? - {lob_name}")
    st.caption(f"Each point is a company with a full 10-year triangle (n = {len(vol)}). Net loss ratio uses the "
               f"hindsight ultimate. Correlation between cession rate and volatility: {corr:+.2f}.")
    st.plotly_chart(fig, width="stretch")

    # ----------------------------------------------------------------- quota share simulation
    with st.container(border=True):
        st.subheader("Quota share reinsurance simulation")
        inp = st.columns(2)
        gross_premium = inp[0].number_input("Gross earned premium ($m)", min_value=0.0, value=10.0, step=0.5)
        gross_claims = inp[1].number_input("Gross ultimate claims ($m)", min_value=0.0, value=7.5, step=0.5)
        # Streamlit text is Markdown: a pair of "$" starts LaTeX, so escape them as "\$"
        st.caption(f"Illustrative portfolio: \\${gross_premium:,.1f}m gross premium and "
                   f"\\${gross_claims:,.1f}m gross ultimate claims.")
        share = st.slider("Proportion ceded to reinsurer", min_value=0, max_value=80, value=5, step=1,
                          format="%d%%") / 100

        rows = ["Ultimate claims", "Earned premium"]           # bottom-to-top in a horizontal bar chart
        gross = [gross_claims, gross_premium]
        retained = [g * (1 - share) for g in gross]
        ceded = [g * share for g in gross]

        def inside_label(values, segment_share):
            # label a segment only when it is wide enough to hold the text
            return [usd_m(v) if segment_share >= 0.12 else "" for v in values]

        fig = go.Figure()
        fig.add_bar(y=rows, x=retained, name="Retained by insurer", orientation="h",
                    marker_color=CATEGORICAL[0], text=inside_label(retained, 1 - share),
                    textposition="inside", insidetextanchor="middle", textfont=dict(color="white"),
                    hovertemplate="Retained: $%{x:,.2f}m<extra></extra>")
        fig.add_bar(y=rows, x=ceded, name="Ceded to reinsurer", orientation="h",
                    marker=dict(color=CATEGORICAL[1], line=dict(color="white", width=2)),
                    text=inside_label(ceded, share), textposition="inside", insidetextanchor="middle",
                    textfont=dict(color="white"), hovertemplate="Ceded: $%{x:,.2f}m<extra></extra>")
        fig.update_layout(barmode="stack", bargap=0.45, height=260, xaxis=dict(visible=False),
                          yaxis=dict(tickfont=dict(size=14)),
                          **{**PLOT_LAYOUT, "hovermode": "y unified",
                             "legend": dict(orientation="h", yanchor="top", y=-0.05, x=0)})
        st.plotly_chart(fig, width="stretch")

        m = st.columns(2)
        m[0].metric("Insurer's net ultimate claims", usd_m(gross_claims * (1 - share)),
                    help=f"Net premium {md_usd_m(gross_premium * (1 - share))}")
        m[1].metric("Reinsurer's assumed claims", usd_m(gross_claims * share),
                    help=f"Ceded premium {md_usd_m(gross_premium * share)}")
        lr = gross_claims / gross_premium if gross_premium else float("nan")
        st.caption(f"Under a pure quota share both sides keep the gross loss ratio ({lr:.1%}); only the volume "
                   "of premium and claims changes. Simplified hypothetical quota share treaty, excluding "
                   "commissions, limits and other treaty terms. This is a simulation, not an observed CAS treaty.")

    with st.expander("Table view"):
        st.dataframe(ri.style.format({"direct": "{:,.0f}", "ceded": "{:,.0f}", "net": "{:,.0f}",
                                      "cession_rate": "{:.1%}"}), width="stretch", hide_index=True)

# --------------------------------------------------------------------------- scenario analysis
with scenario:
    with st.container(border=True):
        st.subheader("Reserve sensitivity analysis")
        inp = st.columns(4)
        premium = inp[0].number_input("Earned premium ($m)", min_value=0.1, value=10.0, step=0.5)
        base_ultimate = inp[1].number_input("Baseline ultimate claims ($m)", min_value=0.0, value=8.0, step=0.5)
        paid = inp[2].number_input("Paid claims ($m)", min_value=0.0, value=5.0, step=0.5)
        expenses = inp[3].number_input("Underwriting expenses ($m)", min_value=0.0, value=1.5, step=0.1)
        st.caption(f"Illustrative portfolio with \\${premium:g}m earned premium, \\${base_ultimate:g}m baseline "
                   f"ultimate claims, \\${paid:g}m paid claims and \\${expenses:g}m underwriting expenses.")

        change = st.slider("Change in estimated ultimate claims", min_value=-20, max_value=30, value=0, step=1,
                           format="%+d%%", help="0% = baseline estimate") / 100

        def results(ultimate: float) -> dict:
            return {
                "reserve": ultimate - paid,
                "profit": premium - ultimate - expenses,
                "loss_ratio": ultimate / premium,
                "combined_ratio": (ultimate + expenses) / premium,
            }

        base, now = results(base_ultimate), results(base_ultimate * (1 + change))
        st.divider()
        row1, row2 = st.columns(2), st.columns(2)
        row1[0].metric("Required reserve", usd_m(now["reserve"]),
                       delta=f"{round_half_up(now['reserve'] - base['reserve']):+,.2f}m vs baseline",
                       delta_color="inverse", delta_arrow="off" if change == 0 else "auto")
        row1[0].caption(f"Baseline: {md_usd_m(base['reserve'])}")
        row1[1].metric("Underwriting profit", usd_m(now["profit"]),
                       delta=f"{round_half_up(now['profit'] - base['profit']):+,.2f}m vs baseline",
                       delta_arrow="off" if change == 0 else "auto")
        row1[1].caption(f"Baseline: {md_usd_m(base['profit'])}"
                        + (" - :red[loss-making]" if now["profit"] < 0 else ""))
        row2[0].metric("Loss ratio", f"{now['loss_ratio']:.1%}",
                       delta=f"{(now['loss_ratio'] - base['loss_ratio']) * 100:+.1f} pts", delta_color="inverse",
                       delta_arrow="off" if change == 0 else "auto")
        row2[1].metric("Combined ratio", f"{now['combined_ratio']:.1%}",
                       delta=f"{(now['combined_ratio'] - base['combined_ratio']) * 100:+.1f} pts",
                       delta_color="inverse", delta_arrow="off" if change == 0 else "auto")

        # Change in ultimate at which the underwriting result is zero (combined ratio 100%)
        if base_ultimate > 0:
            breakeven = (premium - expenses) / base_ultimate - 1
            st.caption(f"Break-even: underwriting profit reaches zero when ultimate claims change by "
                       f"**{round_half_up(breakeven * 100, 1):+.1f}%** from baseline (combined ratio 100%).")
        st.caption("Simplified underwriting illustration, excluding discounting, tax and other accounting "
                   "adjustments. Hypothetical figures, not taken from the CAS data.")
