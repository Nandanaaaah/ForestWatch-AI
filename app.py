"""Canopy — the ForestWatch-AI satellite vegetation monitoring application."""

import importlib
import logging
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
CSS_FILE = ROOT / "dashboard" / "assets" / "style.css"

st.set_page_config(
    page_title="Canopy | ForestWatch-AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)
if CSS_FILE.is_file():
    st.markdown(f"<style>{CSS_FILE.read_text(encoding='utf-8-sig')}</style>",
                unsafe_allow_html=True)

PAGES = {
    "Home": "dashboard.overview",
    "Explore": "dashboard.global_explorer",
    "Imagery": "dashboard.satellite",
    "Hotspots": "dashboard.hotspots",
    "Analytics": "dashboard.analytics",
    "Reports": "dashboard.reports",
}

HEADINGS = {
    "Explore": ("Global explorer", "Explore a world in transition.",
                "Select a location and compare real Sentinel-2 observations."),
    "Imagery": ("Research archive", "Earth, observed from above.",
                "Compare the original satellite imagery and vegetation indices from Rondônia, Brazil."),
    "Hotspots": ("Research archive", "Where the landscape changes.",
                 "Investigate vegetation-change candidates from the Rondônia case study."),
    "Analytics": ("Research archive", "The science behind the signals.",
                  "Understand the methods, U-Net evaluation and uncertainty of the Brazil study."),
    "Reports": ("Research archive", "Research you can explore.",
                "Download the original scientific reports, maps and geographic data."),
}


def navigate(page):
    st.session_state.main_navigation = page


def brand():
    st.markdown(
        '<div class="canopy-brand"><span class="canopy-wordmark">canopy.</span>'
        '<span class="canopy-brand-text">ForestWatch-AI</span></div>',
        unsafe_allow_html=True,
    )


if st.session_state.get("main_navigation") not in PAGES:
    st.session_state.main_navigation = "Home"

with st.container(key="canopy_nav"):
    left, right = st.columns([1.05, 3.15], vertical_alignment="center")
    with left:
        brand()
    with right:
        page = st.radio("Navigation", list(PAGES),
                        key="main_navigation", horizontal=True,
                        label_visibility="collapsed")

if page != "Home":
    label, title, description = HEADINGS[page]
    st.markdown(
        f'<header class="editorial-page-header"><p class="eyebrow">{label}</p>'
        f'<h1>{title}</h1><p class="editorial-intro">{description}</p></header>',
        unsafe_allow_html=True,
    )

# The dynamic explorer remains available even if an archive is missing.
if page not in ("Home", "Explore") and not (ROOT / "database" / "forestwatch.db").is_file():
    st.error("The archived research database is unavailable. Global Explorer can still be used.")
    st.button("Open Global Explorer", on_click=navigate, args=("Explore",))
    st.stop()

try:
    module = importlib.import_module(PAGES[page])
    module.render()
except Exception:
    logging.getLogger(__name__).exception("Dashboard page failed: %s", page)
    st.error("This page could not load. Try refreshing or choose a different page. "
             "If the problem persists, check the deployment logs.")

st.markdown(
    '<div class="canopy-footer"><span>canopy. &nbsp;·&nbsp; ForestWatch-AI</span>'
    '<span>Research prototype · Not independently validated</span></div>',
    unsafe_allow_html=True,
)
