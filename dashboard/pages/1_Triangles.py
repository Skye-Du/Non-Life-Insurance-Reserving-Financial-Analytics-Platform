"""Development triangle explorer."""
import pandas as pd
import streamlit as st

from common import select_company, select_lob
from reserving_platform.reporting import kpis

st.set_page_config(page_title="Triangles", layout="wide")
st.title("Loss Development Triangles")

lob, lob_name = select_lob()
grcode = select_company(lob)
basis = st.sidebar.radio("Triangle", ["Paid", "Reported incurred", "Case reserve"], horizontal=False)
column = {"Paid": "cum_paid_loss", "Reported incurred": "reported_incurred", "Case reserve": "case_reserve"}[basis]

tri = kpis.triangle(lob, grcode, column)
st.subheader(f"Cumulative {basis.lower()} - {lob_name}")
st.dataframe(tri.style.format("{:,.0f}", na_rep=""), width="stretch")

if basis != "Case reserve":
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
    st.dataframe(table.style.format("{:.3f}", na_rep=""),
                 width="stretch")
