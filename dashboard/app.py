"""Reserving dashboard: streamlit run dashboard/app.py"""
import plotly.graph_objects as go
import streamlit as st

from common import COLORS, LABELS, PLOT_LAYOUT, money, select_company, select_lob, select_value_type
from reserving_platform.reporting import kpis

st.set_page_config(page_title="Reserving Analytics", layout="wide")
st.title("Reserve Overview")
st.caption("CAS Schedule P data, valued at 31 Dec 2007. Amounts in USD thousands.")

try:
    lob, lob_name = select_lob()
    grcode = select_company(lob)
    value_type = select_value_type()
    res = kpis.reserve_results(lob, grcode, value_type)
except Exception as e:  # database not built yet
    st.warning(f"No data yet. Run `make etl model` first. ({e})")
    st.stop()

cl = res[res.method == "chain_ladder"]
cc = res[res.method == "cape_cod"]
c = st.columns(4)
c[0].metric(f"{value_type.title()} to date", money(cl.latest.sum()))
c[1].metric("Chain ladder reserve", money(cl.ibnr.sum()))
c[2].metric("Cape Cod reserve", money(cc.ibnr.sum()))
c[3].metric("Actual reserve needed", money(cl.actual_reserve.sum()),
            help="Development to lag 10 that actually emerged after 2007 (hidden from the models).")

fig = go.Figure()
for method, d in (("chain_ladder", cl), ("cape_cod", cc)):
    fig.add_bar(x=d.accident_year, y=d.ultimate, name=LABELS[method], marker_color=COLORS[method],
                hovertemplate="%{y:,.0f}")
fig.add_scatter(x=cl.accident_year, y=cl.actual_ultimate, name=LABELS["actual"], mode="lines+markers",
                line=dict(color=COLORS["actual"], width=2, dash="dot"), marker=dict(size=8),
                hovertemplate="%{y:,.0f}")
fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08,
                  xaxis_title="Accident year", yaxis_title="Ultimate (USD 000s)", **PLOT_LAYOUT)
st.subheader(f"Projected vs actual ultimate by accident year - {lob_name}")
st.plotly_chart(fig, width="stretch")

if grcode is None:
    lr = kpis.lob_summary(lob)
    fig = go.Figure()
    fig.add_scatter(x=lr.accident_year, y=lr.paid_lr_at_valuation, name="Paid LR at 2007", mode="lines+markers",
                    line=dict(color=COLORS["chain_ladder"], width=2), marker=dict(size=8))
    fig.add_scatter(x=lr.accident_year, y=lr.paid_lr_at_lag10, name="Paid LR at lag 10", mode="lines+markers",
                    line=dict(color=COLORS["actual"], width=2, dash="dot"), marker=dict(size=8))
    fig.update_layout(yaxis_tickformat=".0%", xaxis_title="Accident year", **PLOT_LAYOUT)
    st.subheader("Net paid loss ratio (all companies in file)")
    st.plotly_chart(fig, width="stretch")

with st.expander("Table view"):
    cols = ["accident_year", "method", "latest", "ultimate", "ibnr", "std_err", "actual_ultimate", "pct_error"]
    st.dataframe(res[cols], width="stretch", hide_index=True)
