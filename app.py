
"""
ForestWatch-AI
Interactive Satellite Vegetation Monitoring Dashboard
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
    page_title="ForestWatch-AI",
    page_icon="ðŸŒ³",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom styling

if CSS_FILE.exists():
    st.markdown(
        f"<style>{CSS_FILE.read_text(encoding='utf-8-sig')}</style>",
        unsafe_allow_html=True
    )

# Verify database availability

if not DATABASE.exists():
    st.error("ForestWatch database is missing.")
    st.code("python scripts/build_database.py")
    st.stop()

from backend import get_dashboard_summary

@st.cache_data(ttl=300)
def load_summary():
    return get_dashboard_summary()

try:
    summary = load_summary()
except (sqlite3.Error, OSError, ValueError, KeyError) as error:
    st.error(f"Unable to load project database: {error}")
    st.stop()

# Sidebar navigation

with st.sidebar:

    st.markdown("## ðŸŒ³ ForestWatch-AI")

    st.caption(
        "SATELLITE INTELLIGENCE PLATFORM"
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Satellite Imagery",
            "Hotspot Explorer",
            "AI & Analytics",
            "Reports & Downloads"
        ]
    )

    st.divider()

    st.markdown("### Study Area")

    st.write(summary["study_region"])

    st.caption("Baseline observation")
    st.write(summary["baseline_date"])

    st.caption("Recent observation")
    st.write(summary["recent_date"])

    st.caption("Satellite source")
    st.write("Sentinel-2 L2A")

    st.divider()

    st.markdown("### System Status")

    st.success("Database connected")
    st.success("Analysis results available")

    st.caption(
        "Research prototype | Version 1.0"
    )

# Main dashboard header

st.markdown(
    """
    <div class="forest-header">
        <div class="forest-title">
            ForestWatch-AI
        </div>
        <div class="forest-subtitle">
            Satellite-based vegetation change monitoring
            and deep learning-assisted hotspot detection.
            <br>
            RondÃ´nia, Brazil | 2019â€“2026
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# Scientific interpretation notice

st.markdown(
    """
    <div class="forest-warning">
        <b>Research prototype:</b>
        All detected hotspots represent unverified
        vegetation-change candidates, not independently
        confirmed deforestation.
    </div>
    """,
    unsafe_allow_html=True
)

# Navigation configuration

PAGES = {
    "Overview": "dashboard.overview",
    "Satellite Imagery": "dashboard.satellite",
    "Hotspot Explorer": "dashboard.hotspots",
    "AI & Analytics": "dashboard.analytics",
    "Reports & Downloads": "dashboard.reports"
}

# Temporary overview until modules are developed

def temporary_overview():

    st.subheader("Environmental Monitoring Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Study Area",
        f"{summary['total_area_km2']:.2f} kmÂ²"
    )

    c2.metric(
        "Candidate Hotspots",
        f"{summary['total_hotspots']:,}"
    )

    c3.metric(
        "Priority Candidates",
        summary["priority_hotspots"]
    )

    c4.metric(
        "Priority Candidate Area",
        f"{summary['priority_area_ha']:.2f} ha"
    )

    st.divider()

    image = OUTPUTS / "day1_satellite_comparison.png"

    if image.exists():
        st.image(
            str(image),
            caption="Sentinel-2 satellite comparison",
            width="stretch"
        )
    else:
        st.warning("Satellite comparison image missing.")

    st.info(
        "The complete overview module will be "
        "implemented in the next development step."
    )

# Load the selected dashboard module

module = importlib.import_module(PAGES[page])

if callable(getattr(module, "render", None)):
    module.render()

elif page == "Overview":
    temporary_overview()

else:
    st.subheader(page)

    st.info(
        "This dashboard section is currently "
        "under development."
    )

# Footer

st.markdown(
    """
    <div class="forest-footer">
        ForestWatch-AI | Satellite Intelligence
        & Environmental Monitoring<br>
        Sentinel-2 Â· PyTorch Â· SQLite Â· Streamlit
        <br>
        Research prototype â€” Independent validation pending
    </div>
    """,
    unsafe_allow_html=True
)

