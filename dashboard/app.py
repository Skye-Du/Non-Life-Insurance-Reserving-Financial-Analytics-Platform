"""Reporting dashboard: streamlit run dashboard/app.py"""
import plotly.express as px
import streamlit as st

from reserving_platform.reporting.kpis import loss_ratio_by_year, reserve_summary

st.set_page_config(page_title="Reserving Analytics", layout="wide")
st.title("Non-Life Reserving & Financial Analytics")

try:
    summary = reserve_summary()
    cols = st.columns(3)
    cl_row = summary[summary.method == "chain_ladder"].iloc[0]
    cols[0].metric("Paid to date", f"{cl_row.paid_to_date:,.0f}")
    cols[1].metric("Ultimate (CL)", f"{cl_row.ultimate:,.0f}")
    cols[2].metric("IBNR (CL)", f"{cl_row.ibnr:,.0f}")
    st.dataframe(summary, use_container_width=True)

    lr = loss_ratio_by_year()
    st.plotly_chart(px.bar(lr, x="accident_year", y="paid_losses", title="Paid losses by accident year"),
                    use_container_width=True)
except Exception as e:  # database not built yet
    st.warning(f"No data yet. Run `make etl model` first. ({e})")
