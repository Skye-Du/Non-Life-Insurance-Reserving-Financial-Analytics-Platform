"""How well did each method predict the reserves that actually emerged, valuation by valuation?"""
import plotly.graph_objects as go
import streamlit as st

from reserving_platform.reporting import kpis

from common import COLORS, LABELS, PLOT_LAYOUT, POINT_METHODS, feedback_form, page_help, select_lob

st.set_page_config(page_title="Backtest", layout="wide")
st.title("Method Backtest")
page_help("Method Backtest")
feedback_form("Method Backtest")
st.caption("Each valuation year uses only the data known at that year-end. Projections run to the oldest "
           "accident year's age (lag = valuation year - 1997) and are compared with what actually emerged "
           "by that lag. Reserve error = (predicted - actual) / actual.")

lob, lob_name = select_lob()
level = st.sidebar.radio("Level", ["industry", "company"], format_func=str.title)
value_type = st.sidebar.radio("Loss basis", ["paid", "incurred"], format_func=str.title)

summary = kpis.backtest_summary(level, value_type)
metric = "reserve_error_pct" if level == "industry" else "median_abs_error_pct"
metric_label = "Total reserve error" if level == "industry" else "Median absolute company error"
methods = [m for m in POINT_METHODS if (summary.method == m).any()]

# 1. Error over valuation years for the selected line
d = summary[summary.lob == lob]
fig = go.Figure()
for m in methods:
    dm = d[d.method == m]
    fig.add_scatter(x=dm.valuation_year, y=dm[metric], name=LABELS[m], mode="lines+markers",
                    line=dict(color=COLORS[m], width=2), marker=dict(size=8), hovertemplate="%{y:.1%}")
if level == "industry":
    fig.add_hline(y=0, line_color=COLORS["target"], line_width=1)
fig.update_layout(xaxis_title="Valuation year", xaxis_dtick=1, yaxis_tickformat=".0%", **PLOT_LAYOUT)
st.subheader(f"{metric_label} by valuation year - {lob_name}, {value_type}")
st.plotly_chart(fig, width="stretch")

# 2. All lines at one valuation
years = sorted(summary.valuation_year.unique())
v = st.select_slider("Valuation year", options=years, value=years[-1])
dv = summary[summary.valuation_year == v]
fig = go.Figure()
for m in methods:
    dm = dv[dv.method == m]
    fig.add_bar(y=dm.lob_name, x=dm[metric], name=LABELS[m], orientation="h",
                marker_color=COLORS[m], hovertemplate="%{x:.1%}")
fig.add_vline(x=0, line_color=COLORS["target"], line_width=1)
fig.update_layout(barmode="group", bargap=0.25, xaxis_tickformat=".0%",
                  **{**PLOT_LAYOUT, "hovermode": "y unified"})
st.subheader(f"{metric_label} by line - valued {v}")
st.plotly_chart(fig, width="stretch")

# 3. Mack calibration
cov = kpis.mack_coverage(level, value_type)
by_line = (cov.assign(w=cov.coverage_90 * cov.n_triangles, a=cov.share_above_p95 * cov.n_triangles)
           .groupby("lob_name")[["w", "a", "n_triangles"]].sum())
by_line["coverage_90"] = by_line.w / by_line.n_triangles
by_line["share_above_p95"] = by_line.a / by_line.n_triangles
fig = go.Figure()
fig.add_bar(y=by_line.index, x=by_line.coverage_90, orientation="h", name="Inside 90% range",
            marker_color=COLORS["chain_ladder"], hovertemplate="%{x:.0%}")
fig.add_vline(x=0.9, line_color=COLORS["target"], line_width=1, line_dash="dash",
              annotation_text="90% target", annotation_position="top")
fig.update_layout(xaxis_tickformat=".0%", xaxis_range=[0, 1], showlegend=False,
                  **{**PLOT_LAYOUT, "hovermode": "y unified"})
st.subheader("Mack calibration: actual reserve inside the 5th-95th percentile range")
st.caption("Share of triangles (all valuations) whose actual total reserve fell inside Mack's 90% "
           "interval. A well-calibrated model is near 90%.")
st.plotly_chart(fig, width="stretch")

# 4. Machine learning methods: what the blend trusts and what drives gradient boosting
st.header("Machine learning methods")
st.caption("Gradient boosting learns claims development from all companies at once. The learned blend "
           "weights the four methods by how well each predicted the development that has since emerged, "
           "using only data known at the valuation.")
weights = kpis.blend_weights(lob, value_type, v)
blend_methods = [m for m in POINT_METHODS if m in set(weights.method)]
fig = go.Figure()
for m in blend_methods:
    dm = weights[weights.method == m]
    fig.add_bar(y=dm.age_bucket, x=dm.weight, name=LABELS[m], orientation="h", marker_color=COLORS[m],
                marker_line=dict(color="white", width=2), hovertemplate="%{x:.0%}")
fig.update_layout(barmode="stack", xaxis_tickformat=".0%", xaxis_range=[0, 1],
                  yaxis_title="Accident year age (years of data)", yaxis_type="category",
                  **{**PLOT_LAYOUT, "hovermode": "y unified"})
st.subheader(f"Learned blend weights - {lob_name}, {value_type}, valued {v}")
fallback = weights.drop_duplicates("age_bucket").query("basis != 'age group'")
st.caption("Age 1 = the latest accident year. "
           + ("Age groups with too few observations use the line's overall weights "
              f"({', '.join(fallback.age_bucket)}: {', '.join(sorted(set(fallback.basis)))} weights)."
              if len(fallback) else "Every age group has enough observations for its own weights."))
st.plotly_chart(fig, width="stretch")

imp = kpis.ml_importance(value_type)
imp["share"] = imp.importance.clip(lower=0) / imp.importance.clip(lower=0).sum()
imp = imp.sort_values("share")
fig = go.Figure()
fig.add_bar(y=imp.feature_label, x=imp.share, orientation="h", marker_color=COLORS["gradient_boosting"],
            hovertemplate="%{x:.1%}", name="")
fig.update_layout(xaxis_tickformat=".0%", showlegend=False, **{**PLOT_LAYOUT, "hovermode": "y unified"})
st.subheader(f"What drives the gradient boosting model ({value_type}, valued {kpis.current_valuation()})")
st.caption("Share of the model's accuracy lost when each input is shuffled (permutation importance).")
st.plotly_chart(fig, width="stretch")

with st.expander("Table view"):
    st.dataframe(summary.drop(columns=["lob", "level", "value_type"]).style.format({
        "predicted_reserve": "{:,.0f}", "actual_reserve": "{:,.0f}",
        "reserve_error_pct": "{:.1%}", "median_abs_error_pct": "{:.1%}"}, na_rep=""),
        width="stretch", hide_index=True)
    st.dataframe(cov.drop(columns=["lob", "level", "value_type"]).style.format({
        "coverage_90": "{:.0%}", "share_above_p95": "{:.0%}"}), width="stretch", hide_index=True)
    st.dataframe(weights.assign(method=weights.method.map(LABELS)).style.format({"weight": "{:.0%}"}),
                 width="stretch", hide_index=True)
