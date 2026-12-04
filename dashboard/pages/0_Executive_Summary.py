"""Executive summary: key messages with supporting figures, plus approved AI commentary."""
import json

import plotly.graph_objects as go
import streamlit as st

from reserving_platform.close import commentary as cm
from reserving_platform.reporting import executive as ex

from common import CATEGORICAL, COLORS, PLOT_LAYOUT, feedback_form, page_help

st.set_page_config(page_title="Executive Summary", layout="wide")
st.title("Executive Summary")
page_help("Executive Summary")
feedback_form("Executive Summary")

inputs = ex.load_inputs()
year = inputs["close_year"]
st.caption(f"Reserving position at 31 Dec {year}: US non-life Schedule P data for all modelled companies, net of "
           "reinsurance. Every figure is calculated from the platform's tables; follow the links for detail.")


def md(text: str) -> str:
    return text.replace("$", r"\$")      # a pair of $ would render as LaTeX


figures = ex.headline_figures(inputs)
for col, (label, value, delta) in zip(st.columns(len(figures)), figures, strict=True):
    col.metric(label, value, delta=delta, delta_color="off")

if inputs["roll"].empty:
    st.info(f"The {year} close pack has not been built, so the reserve movement and watch-item messages are "
            "missing. Build it on the Year-end Reserve Close Pack page.")


def mini_chart(m: ex.Message) -> go.Figure:
    d = m.data.sort_values("value")
    fmt = ".0%" if m.value_format == "pct" else ".2f"
    text = d["label"] if "label" in d else None
    fig = go.Figure(go.Bar(
        y=d.line, x=d.value, orientation="h", marker_color=CATEGORICAL[0], text=text,
        textposition="inside", insidetextanchor="start", textfont=dict(color="white"),
        hovertemplate=f"%{{y}}: %{{x:{fmt}}}<extra></extra>"))
    if m.reference is not None:
        fig.add_vline(x=m.reference, line_color=COLORS["actual"], line_width=1.5,
                      line_dash="dot" if m.reference_label else "solid",
                      annotation_text=m.reference_label or None, annotation_position="top")
    layout = {**PLOT_LAYOUT, "hovermode": "closest", "margin": dict(t=24, l=10, r=10, b=10)}
    fig.update_layout(height=60 + 30 * len(d), showlegend=False, xaxis_tickformat=fmt, **layout)
    return fig


messages = ex.key_messages(inputs)
cols = st.columns(2)
for i, m in enumerate(messages, 1):
    with cols[(i - 1) % 2].container(border=True):
        st.markdown(f"**{i}. {md(m.title)}**")
        st.metric(m.figure_label, m.figure)
        st.markdown(md(m.text))
        st.plotly_chart(mini_chart(m), width="stretch", key=f"chart_{m.key}")
        try:
            st.page_link(m.page, label=f"Details: {m.page_label}", icon=":material/arrow_forward:")
        except Exception:        # page links need the full multipage app (not available in some test runs)
            st.caption(f"Details: {m.page_label} page")

# --------------------------------------------------------------------------- approved AI commentary
st.subheader(f"Reserving committee commentary, {year}")
rec = cm.latest_commentary(year)
approved_text = ""
if rec is not None and rec.status == "approved":
    text = json.loads(rec.rendered_json)
    approved_text = f"{text['headline']}\n\n{text['overview']}"
    with st.container(border=True):
        st.markdown(f"**{md(text['headline'])}**")
        st.markdown(md(text["overview"]))
        st.caption(f"Drafted by {rec.model} from the close-pack figures; approved by {rec.reviewer} "
                   f"on {rec.reviewed_at[:10]}.")
else:
    st.info("No approved commentary for this close yet. AI drafts appear here only after a reviewer approves "
            "them on the Year-end Reserve Close Pack page.")

st.download_button(
    "Download summary (Markdown)",
    data=ex.to_markdown(messages, figures, year, approved_text),
    file_name=f"executive_summary_{year}.md", mime="text/markdown")
