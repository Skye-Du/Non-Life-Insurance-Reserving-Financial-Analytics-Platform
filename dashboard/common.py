"""Shared dashboard helpers: colours, sidebar filters, formatting."""
import streamlit as st

from reserving_platform.reporting import kpis

# Colour follows the entity on every page (never re-assigned by rank).
# Categorical slots 1-3 of the reference palette, in fixed order; actual outcome is neutral grey.
COLORS = {"chain_ladder": "#257de0", "cape_cod": "#f47230", "bornhuetter_ferguson": "#00b894",
          "booked": "#f2a600", "gradient_boosting": "#ee7fac", "ml_blend": "#008a17", "deep_triangle": "#6a4ce2",
          "actual": "#6b6b6b", "target": "#9c9c9c"}
# Fixed categorical order (slots 1-6) for charts whose series are lines of business
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
LABELS = {"chain_ladder": "Chain ladder", "cape_cod": "Cape Cod", "bornhuetter_ferguson": "Bornhuetter-Ferguson",
          "mack": "Mack", "gradient_boosting": "Gradient boosting (ML)", "ml_blend": "Learned blend (ML)",
          "deep_triangle": "DeepTriangle (neural net)",
          "actual": "Actual"}
TRADITIONAL_METHODS = ["chain_ladder", "bornhuetter_ferguson", "cape_cod"]   # Mack = chain ladder + uncertainty
ML_METHODS = ["gradient_boosting", "ml_blend", "deep_triangle"]
POINT_METHODS = TRADITIONAL_METHODS + ML_METHODS   # pages show only the methods present in the data
# Chart titles are rendered with st.subheader, so the top margin only has to hold the legend.
PLOT_LAYOUT = dict(template="plotly_white", hovermode="x unified", margin=dict(t=40, l=10, r=10, b=10),
                   legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text=""))


@st.cache_data
def _lobs():
    return kpis.lines_of_business()


@st.cache_data
def _companies(lob):
    return kpis.companies(lob)


def select_lob() -> tuple[str, str]:
    lobs = _lobs()
    name = st.sidebar.selectbox("Line of business", lobs.lob_name)
    return lobs.loc[lobs.lob_name == name, "lob"].item(), name


def select_company(lob: str) -> int | None:
    """Returns None for 'All companies' (industry level)."""
    cos = _companies(lob)
    options = ["All companies"] + [f"{r.company_name} ({r.grcode})" for r in cos.itertuples()]
    choice = st.sidebar.selectbox("Company", options)
    return None if choice == "All companies" else int(choice.rsplit("(", 1)[1].rstrip(")"))


def select_value_type() -> str:
    return st.sidebar.radio("Loss basis", ["paid", "incurred"], format_func=str.title, horizontal=True)


def money(x: float) -> str:
    return f"{x / 1000:,.1f}m" if abs(x) >= 1000 else f"{x:,.0f}k"   # Schedule P is in $000s


# --------------------------------------------------------------------------- adoption helpers

def page_help(title: str) -> None:
    """'How to read this page' panel, showing this page's section of docs/user_guide.md."""
    from reserving_platform.reporting.feedback import guide_section
    with st.expander("How to read this page"):
        st.markdown(guide_section(title).replace("$", r"\$"))
        st.caption("From the user guide: docs/user_guide.md")


def feedback_form(page: str) -> None:
    """Sidebar feedback form on every page; entries go to reports/output/feedback.jsonl."""
    from reserving_platform.reporting.feedback import record
    with st.sidebar.expander("Give feedback"):
        with st.form(f"feedback_{page}", clear_on_submit=True):
            rating = st.radio("Was this page useful?", ["Yes", "Partly", "No"], horizontal=True)
            comment = st.text_area("What would make it better?", placeholder="Optional")
            if st.form_submit_button("Send"):
                record(page, rating, comment)
                st.success("Thank you - sent to the platform team.")
