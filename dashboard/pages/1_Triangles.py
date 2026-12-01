"""Development triangle explorer."""
import streamlit as st

from reserving_platform.modelling.triangles import build_triangle, load_triangle_data

st.title("Loss Development Triangles")
try:
    tri = build_triangle(load_triangle_data())
    st.subheader("Cumulative paid")
    st.dataframe(tri.to_frame())
    st.subheader("Age-to-age factors")
    st.dataframe(tri.link_ratio.to_frame())
except Exception as e:
    st.warning(f"No data yet. Run `make etl` first. ({e})")
