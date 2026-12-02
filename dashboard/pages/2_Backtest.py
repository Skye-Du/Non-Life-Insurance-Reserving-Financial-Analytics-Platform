"""How well did each method predict the reserves that actually emerged?"""
import plotly.graph_objects as go
import streamlit as st

from common import COLORS, LABELS, PLOT_LAYOUT
from reserving_platform.reporting import kpis

st.set_page_config(page_title="Backtest", layout="wide")
st.title("Method Backtest")
st.caption("Models see only data known at 31 Dec 2007. Reserve error = (predicted - actual) / actual, "
           "where actual is development to lag 10 taken from the later diagonals.")

level = st.sidebar.radio("Level", ["industry", "company"], format_func=str.title)
value_type = st.sidebar.radio("Loss basis", ["paid", "incurred"], format_func=str.title)

sc = kpis.backtest_scorecard(level)
sc = sc[sc.value_type == value_type]
metric = "reserve_error_pct" if level == "industry" else "median_abs_error_pct"
metric_label = "Total reserve error" if level == "industry" else "Median absolute company error"

fig = go.Figure()
for method in ("chain_ladder", "cape_cod"):
    d = sc[sc.method == method]
    fig.add_bar(y=d.lob_name, x=d[metric], name=LABELS[method], orientation="h",
                marker_color=COLORS[method], hovertemplate="%{x:.1%}")
fig.add_vline(x=0, line_color="#9c9c9c", line_width=1)
fig.update_layout(barmode="group", bargap=0.3,
                  xaxis_tickformat=".0%", **{**PLOT_LAYOUT, "hovermode": "y unified"})
st.subheader(f"{metric_label} by line - {value_type}")
st.plotly_chart(fig, width="stretch")

with st.expander("Table view", expanded=True):
    st.dataframe(sc.drop(columns=["lob"]).style.format({
        "predicted_reserve": "{:,.0f}", "actual_reserve": "{:,.0f}",
        "reserve_error_pct": "{:.1%}", "median_abs_error_pct": "{:.1%}"}),
        width="stretch", hide_index=True)
