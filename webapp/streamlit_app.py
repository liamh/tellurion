"""Tellurion teaching app: the entrypoint.

Run from the repository root with

    streamlit run webapp/streamlit_app.py

Pages live in ``app_pages/`` and are grouped in the sidebar like the
tutorials page. Shared pieces are in ``common.py``. See issue #144.
"""

import common
import streamlit as st

st.set_page_config(page_title="Tellurion", page_icon="🛰️", layout="wide")
common.use_bundled_java_if_needed()

# Sections follow the tutorials page; more pages are added as they're built
pages = {
    "Getting started": [
        st.Page(
            "app_pages/orbit_explorer.py",
            title="Orbit explorer",
            icon=":material/public:",
            default=True,
        ),
    ],
    "Toolkit": [
        st.Page(
            "app_pages/toolkit_orbits.py",
            title="Orbit selector",
            icon=":material/orbit:",
        ),
    ],
}

st.navigation(pages).run()
