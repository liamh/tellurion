"""Toolkit: try the orbit selector, and see what it returns."""

import streamlit as st

from tellurion.webapp import orbit_selector
from tellurion.webapp.orbits import SOURCES, TABLES

st.title("Orbit selector")
st.markdown(
    "A page to try a part of `tellurion.webapp` (#381) on. Another page would call "
    "`orbit_selector()` and use the orbits it returns."
)

with st.sidebar:
    st.header("The caller's options")
    one = st.checkbox("Only one orbit", help="limit=1")
    satellite = st.checkbox("Satellite properties", value=True)
    sources = st.multiselect(
        "Sources", list(SOURCES), default=list(SOURCES), format_func=SOURCES.get
    )
    tables = st.multiselect(
        "Tables at first",
        list(TABLES),
        default=["keplerian", "state"],
        format_func=TABLES.get,
    )
    choose_tables = st.checkbox("The user can choose tables", value=True)

orbits = orbit_selector(
    limit=1 if one else None,
    sources=sources or list(SOURCES),
    satellite=satellite,
    tables=tables,
    choose_tables=choose_tables,
    default=["leo2"],
)

st.header("What the page gets")
if not orbits:
    st.info("No orbits yet.")
for orbit in orbits:
    with st.expander(orbit.name):
        st.write(f"`given` is a `{type(orbit.given).__name__}`, made by")
        st.code(orbit.code, language="python")
        st.write("`satellite` is")
        st.code(repr(orbit.satellite), language="python")
