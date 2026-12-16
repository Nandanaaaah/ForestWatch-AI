
"""
ForestWatch-AI
Canopy Monitor - Global Vegetation Intelligence
"""

import sys
import sqlite3
import importlib
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
OUTPUTS = ROOT / "outputs"
DATABASE = ROOT / "database" / "forestwatch.db"
CSS_FILE = ROOT / "dashboard" / "assets" / "style.css"

sys.path.insert(0, str(SCRIPTS))

st.set_page_config(
    page_title="Canopy Monitor | ForestWatch-AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Shared website styling

if CSS_FILE.exists():

    st.markdown(
        f"<style>{CSS_FILE.read_text(encoding='utf-8-sig')}</style>",
        unsafe_allow_html=True
    )


# Navigation configuration

PAGES = {
    "Overview": "dashboard.overview",
    "Global Explorer": "dashboard.global_explorer",
    "Satellite Imagery": "dashboard.satellite",
    "Hotspot Explorer": "dashboard.hotspots",
    "AI & Analytics": "dashboard.analytics",
    "Reports & Downloads": "dashboard.reports"
}


# Website identity

st.markdown(
    """
    <div class="editorial-brand">
        <div class="editorial-wordmark">
            canopy.
        </div>
        <div class="editorial-tagline">
            EARTH OBSERVATION & VEGETATION INTELLIGENCE
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# Horizontal navigation

page = st.radio(
    "Website navigation",
    options=list(PAGES.keys()),
    horizontal=True,
    label_visibility="collapsed",
    key="main_navigation"
)

st.divider()


# Page-specific editorial headings

HEADINGS = {
    "Overview": (
        "01 / THE CHANGING EARTH",
        "A closer look at our planet.",
        "Satellite observations, environmental change "
        "and the intelligence behind forest monitoring."
    ),
    "Global Explorer": (
        "02 / GLOBAL OBSERVATION",
        "Explore a world in transition.",
        "Choose a location and investigate vegetation "
        "change using real Sentinel-2 observations."
    ),
    "Satellite Imagery": (
        "03 / SATELLITE ARCHIVE",
        "Earth, observed from above.",
        "Explore the original Rondônia, Brazil "
        "satellite observations from 2019 to 2026."
    ),
    "Hotspot Explorer": (
        "04 / GEOGRAPHIC INTELLIGENCE",
        "Where the landscape changes.",
        "Investigate candidate vegetation-loss hotspots "
        "from our original Brazil case study."
    ),
    "AI & Analytics": (
        "05 / RESEARCH & INTELLIGENCE",
        "The science behind the signals.",
        "Explore model evaluation, vegetation statistics "
        "and the limitations of our Brazil research."
    ),
    "Reports & Downloads": (
        "06 / OPEN RESEARCH",
        "Evidence worth exploring.",
        "Access datasets, visualizations and reports "
        "from the original ForestWatch-AI study."
    )
}

eyebrow, heading, description = HEADINGS[page]

st.markdown(
    f"""
    <div class="editorial-page-header">
        <div class="editorial-eyebrow">
            {eyebrow}
        </div>
        <h1>{heading}</h1>
        <p>{description}</p>
    </div>
    """,
    unsafe_allow_html=True
)


# Database verification for existing research pages

if page != "Global Explorer":

    if not DATABASE.exists():

        st.error("Research database is missing.")
        st.code("python scripts/build_database.py")
        st.stop()

    from backend import get_dashboard_summary

    @st.cache_data(ttl=300)
    def load_summary():
        return get_dashboard_summary()

    try:

        summary = load_summary()

    except (sqlite3.Error, OSError, ValueError, KeyError) as error:

        st.error(f"Unable to load research database: {error}")
        st.stop()

    st.caption(
        "RESEARCH ARCHIVE / "
        "Rondônia, Brazil / 2019–2026"
    )


# Scientific transparency

st.markdown(
    """
    <div class="forest-warning">
        <b>Research notice.</b>
        Vegetation-change candidates are not
        independently confirmed deforestation.
    </div>
    """,
    unsafe_allow_html=True
)


# Render selected page

try:

    module = importlib.import_module(PAGES[page])

    if callable(getattr(module, "render", None)):

        module.render()

    else:

        st.warning("This section is under development.")

except Exception as error:

    st.error(f"Unable to load this section: {error}")


# Shared website footer

st.divider()

st.markdown(
    """
    <div class="editorial-footer">

        <div class="editorial-footer-brand">
            canopy.
        </div>

        <p>
            Observing Earth. Understanding change.
        </p>

        <p>
            An independent environmental monitoring
            research project by ForestWatch-AI.
        </p>

        <p>
            Copernicus Sentinel-2 |
            Python | Streamlit
        </p>

        <small>
            Research prototype.
            Independent scientific validation pending.
        </small>

    </div>
    """,
    unsafe_allow_html=True
)
