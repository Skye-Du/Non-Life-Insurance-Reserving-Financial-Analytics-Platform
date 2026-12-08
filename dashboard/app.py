"""Reserving dashboard: streamlit run dashboard/app.py"""
import plotly.graph_objects as go
import streamlit as st

from reserving_platform.reporting import kpis

from common import (
    COLORS,
    LABELS,
    ML_METHODS,
    PLOT_LAYOUT,
    POINT_METHODS,
    TRADITIONAL_METHODS,
    feedback_form,
    money,
    page_help,
    select_company,
    select_lob,
    select_value_type,
)

st.set_page_config(page_title="Reserving Analytics", layout="wide")
st.title("Reserve Overview")
page_help("Reserve Overview")
feedback_form("Reserve Overview")
with st.sidebar.expander("What's new"):
    from reserving_platform.reporting.feedback import latest_changes
    st.markdown(latest_changes(1))

try:
    valuation = kpis.current_valuation()
    lob, lob_name = select_lob()
    grcode = select_company(lob)
    value_type = select_value_type()
    res = kpis.reserve_results(lob, grcode, value_type)
    tot = kpis.mack_totals(lob, grcode, value_type)
except Exception as e:  # database not built yet
    st.warning(f"No data yet. Run `make etl model` first. ({e})")
    st.stop()

st.caption(f"CAS Schedule P data valued at 31 Dec {valuation}. Amounts in USD thousands. "
           f"Reserves are projected to lag 10 with no tail factor.")
methods = [m for m in POINT_METHODS if (res.method == m).any()]   # DeepTriangle only after `make deep`
by_method = {m: res[res.method == m] for m in methods + ["mack"]}

st.subheader("Point estimates")
# Same four-column grid as the Mack row: losses to date + traditional methods, then the ML methods
c = st.columns(4)
c[0].metric(f"{value_type.title()} to date", money(by_method["chain_ladder"].latest.sum()))
for col, m in zip(c[1:], [m for m in methods if m in TRADITIONAL_METHODS], strict=False):
    col.metric(f"{LABELS[m]} reserve", money(by_method[m].ibnr.sum()))
ml = [m for m in methods if m in ML_METHODS]
if ml:
    st.caption("Machine learning methods")
    c = st.columns(4)
    for col, m in zip(c, ml, strict=False):
        col.metric(f"{LABELS[m]} reserve", money(by_method[m].ibnr.sum()))

st.subheader("Reserve uncertainty (Mack)")
c = st.columns(4)
cv = tot.std_err / tot.ibnr if tot.ibnr else float("nan")
c[0].metric("Standard error", money(tot.std_err), help=f"Coefficient of variation {cv:.1%}")
c[1].metric("75th percentile reserve", money(tot.reserve_p75))
c[2].metric("95th percentile reserve", money(tot.reserve_p95))
c[3].metric("Actual reserve needed", money(by_method["chain_ladder"].actual_reserve.sum()),
            help="Development to lag 10 that actually emerged after the valuation (hidden from the models).")

# Reserve by accident year: methods side by side, Mack 5-95% range on the chain ladder bar
mk = by_method["mack"].set_index("accident_year")
fig = go.Figure()
for m in methods:
    d = by_method[m]
    bar = dict(x=d.accident_year, y=d.ibnr, name=LABELS[m], marker_color=COLORS[m],
               hovertemplate="%{y:,.0f}")
    if m == "chain_ladder":
        bar["error_y"] = dict(type="data", symmetric=False, color="#6b6b6b", thickness=1.5, width=4,
                              array=(mk.reserve_p95 - mk.ibnr).reindex(d.accident_year).values,
                              arrayminus=(mk.ibnr - mk.reserve_p05).reindex(d.accident_year).values)
        bar["name"] = "Chain ladder (Mack 90% range)"
    fig.add_bar(**bar)
actual = by_method["chain_ladder"]
fig.add_scatter(x=actual.accident_year, y=actual.actual_reserve, name=LABELS["actual"], mode="lines+markers",
                line=dict(color=COLORS["actual"], width=2, dash="dot"), marker=dict(size=8),
                hovertemplate="%{y:,.0f}")
fig.update_layout(barmode="group", bargap=0.2, bargroupgap=0.08,
                  xaxis_title="Accident year", yaxis_title="Reserve (USD 000s)", **PLOT_LAYOUT)
st.subheader(f"Reserve by accident year - {lob_name}")
st.plotly_chart(fig, width="stretch")

if grcode is None:
    lr = kpis.lob_summary(lob)
    fig = go.Figure()
    fig.add_scatter(x=lr.accident_year, y=lr.paid_lr_at_valuation, name=f"Paid LR at {valuation}",
                    mode="lines+markers", line=dict(color=COLORS["chain_ladder"], width=2), marker=dict(size=8))
    fig.add_scatter(x=lr.accident_year, y=lr.paid_lr_at_lag10, name="Paid LR at lag 10", mode="lines+markers",
                    line=dict(color=COLORS["actual"], width=2, dash="dot"), marker=dict(size=8))
    fig.update_layout(yaxis_tickformat=".0%", xaxis_title="Accident year", **PLOT_LAYOUT)
    st.subheader("Net paid loss ratio (all companies in file)")
    st.plotly_chart(fig, width="stretch")

with st.expander("Table view"):
    cols = ["accident_year", "method", "latest", "premium", "elr", "ultimate", "ibnr", "std_err",
            "reserve_p05", "reserve_p95", "actual_reserve", "pct_error"]
    st.dataframe(res[cols].style.format({c: "{:,.0f}" for c in cols[2:] if c not in ("elr", "pct_error")}
                                        | {"elr": "{:.3f}", "pct_error": "{:.1%}"}, na_rep=""),
                 width="stretch", hide_index=True)
