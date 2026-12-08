"""Development triangle explorer, with projected future development by method."""
import pandas as pd
import streamlit as st

from reserving_platform.reporting import kpis

from common import LABELS, feedback_form, page_help, select_company, select_lob

st.set_page_config(page_title="Triangles", layout="wide")
st.title("Loss Development Triangles")
page_help("Loss Development Triangles")
feedback_form("Loss Development Triangles")

lob, lob_name = select_lob()
grcode = select_company(lob)
# label -> (fact table column, model value type; None = not modelled)
BASES = {"Paid": ("cum_paid_loss", "paid"),
         "Reported incurred": ("reported_incurred", "incurred"),
         "Case reserve": ("case_reserve", None)}
basis = st.sidebar.radio("Triangle", list(BASES))
column, value_type = BASES[basis]

FUTURE_OPTIONS = {"None": None, "Chain ladder": "chain_ladder", "Bornhuetter-Ferguson": "bornhuetter_ferguson",
                  "Cape Cod": "cape_cod", "Gradient boosting (ML)": "gradient_boosting",
                  "Learned blend (ML)": "ml_blend", "DeepTriangle (neural net)": "deep_triangle",
                  "Actual outcome (hindsight)": "actual"}
if "deep_triangle" not in kpis.methods_available():
    FUTURE_OPTIONS.pop("DeepTriangle (neural net)")                # not trained yet (`make deep`)
future = None
if value_type:
    choice = st.sidebar.selectbox("Future development", list(FUTURE_OPTIONS),
                                  help="Fill the lower triangle with each method's expected development, "
                                       "or with what actually emerged after the valuation.")
    future = FUTURE_OPTIONS[choice]

tri = kpis.triangle(lob, grcode, column)
valuation = kpis.current_valuation()

if future:
    projected = kpis.future_development(lob, grcode, value_type, future).reindex_like(tri)
    full = tri.combine_first(projected)
    is_future = tri.isna() & projected.notna()
    reserve = full.iloc[:, -1] - tri.ffill(axis=1).iloc[:, -1]
    label = "Actual" if future == "actual" else LABELS[future]
    full[f"{label} ultimate"] = full.iloc[:, -1]
    full["Reserve"] = reserve

    def shade(df: pd.DataFrame) -> pd.DataFrame:
        style = pd.DataFrame("", index=df.index, columns=df.columns)
        style.loc[:, is_future.columns] = is_future.replace(
            {True: "background-color: rgba(37,125,224,0.14); font-style: italic", False: ""})
        style[["Reserve", f"{label} ultimate"]] = "font-weight: 600"
        return style

    st.subheader(f"Cumulative {basis.lower()} - {lob_name}, with {label.lower()} future development")
    st.caption(f"Plain cells: known at 31 Dec {valuation}. Shaded italic cells: "
               + ("actual development after the valuation, hidden from the models."
                  if future == "actual" else f"expected development under {label} (no tail factor)."))
    full.loc["Total"] = full[[f"{label} ultimate", "Reserve"]].sum().reindex(full.columns)
    # mixed int/str labels break the table: use strings throughout
    full.index, full.columns = full.index.astype(str), full.columns.astype(str)
    is_future.index, is_future.columns = is_future.index.astype(str), is_future.columns.astype(str)
    st.dataframe(full.style.apply(shade, axis=None, subset=pd.IndexSlice[is_future.index, :])
                 .format("{:,.0f}", na_rep=""), width="stretch")
else:
    st.subheader(f"Cumulative {basis.lower()} - {lob_name}")
    st.dataframe(tri.style.format("{:,.0f}", na_rep=""), width="stretch")

if value_type:   # development factors only make sense for paid / incurred
    # Age-to-age factors and volume-weighted averages
    ata = tri.shift(-1, axis=1) / tri
    ata = ata.iloc[:, :-1]
    ata.columns = [f"{c}-{c + 1}" for c in tri.columns[:-1]]
    vw = (tri.shift(-1, axis=1).iloc[:, :-1].where(ata.notna().values).sum()
          / tri.iloc[:, :-1].where(ata.notna().values).sum())
    vw.index = ata.columns
    table = pd.concat([ata, vw.to_frame("Volume-weighted").T])
    table.index = table.index.astype(str)
    st.subheader("Age-to-age factors")
    st.dataframe(table.style.format("{:.3f}", na_rep=""), width="stretch")
