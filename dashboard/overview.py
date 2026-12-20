"""Public landing page and a compact overview of the published case study."""
from pathlib import Path
import base64

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
PHOTO = ROOT / "dashboard" / "assets" / "hero_amazon.jpg"
COLORS = {"Both methods": "#416443", "AI only": "#B17840", "NDVI only": "#6E8B99"}
LABELS = {"both_methods": "Both methods", "ai_only": "AI only", "ndvi_only": "NDVI only"}


def go(page):
    st.session_state.main_navigation = page


def chart_style(fig, height=310):
    fig.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font_color="#18372d",
                      font_family="Arial", height=height,
                      margin=dict(l=12, r=12, t=42, b=12))
    return fig


@st.cache_data(show_spinner=False)
def hero_style():
    if not PHOTO.is_file():
        return ""
    photo = base64.b64encode(PHOTO.read_bytes()).decode("ascii")
    return (f'<style>.st-key-home_hero{{background-image:linear-gradient(90deg,'
            'rgba(12,35,27,.97) 0%,rgba(12,35,27,.84) 37%,rgba(12,35,27,.40) 66%,rgba(12,35,27,.12) 100%),'
            f'url("data:image/jpeg;base64,{photo}");}}</style>')


def render():
    st.markdown(hero_style(), unsafe_allow_html=True)
    with st.container(key="home_hero"):
        st.markdown(
            '<div class="hero-copy"><p class="eyebrow">Satellite vegetation monitoring</p>'
            '<h1>See how Earth’s<br><em>landscapes change.</em></h1>'
            '<p class="hero-deck">Compare real satellite observations across time, '
            'measure changes in vegetation and identify areas for further investigation.</p></div>',
            unsafe_allow_html=True)
        a, b, _ = st.columns([1.05, 1.15, 2.4])
        a.button("Start an analysis", type="primary", on_click=go, args=("Explore",), width="stretch")
        b.button("Browse the imagery", on_click=go, args=("Imagery",), width="stretch")
    if PHOTO.is_file():
        st.markdown('<div class="photo-credit">Amazon River, Brazil · '
                    '<a href="https://www.pexels.com/photo/aerial-view-of-amazon-river-bend-with-lush-rainforest-29759408/" '
                    'target="_blank" rel="noopener noreferrer">Gustavo Denuncio / Pexels</a></div>',
                    unsafe_allow_html=True)

    if not (ROOT / "database" / "forestwatch.db").exists():
        st.info("The published research archive is currently unavailable.")
        return
    from backend import (get_dashboard_summary, get_category_summary, get_priority_hotspots,
                         get_comparison_statistics)
    summary = get_dashboard_summary()

    st.markdown('<div class="study-heading"><p class="eyebrow">Published case study</p>'
                '<h2>Rondônia, Brazil</h2><p>29 August 2019 — 28 September 2026 · Sentinel-2 L2A</p></div>',
                unsafe_allow_html=True)
    cols = st.columns(4)
    cols[0].metric("Study area", f"{summary['total_area_km2']:.2f} km²")
    cols[1].metric("Candidate hotspots", f"{summary['total_hotspots']:,}")
    cols[2].metric("Priority candidates", f"{summary['priority_hotspots']:,}")
    cols[3].metric("Priority candidate area", f"{summary['priority_area_ha']:.2f} ha")
    st.caption("Candidates are unverified vegetation changes, not confirmed deforestation.")

    with st.container(border=True, key="home_case_study"):
        a,b=st.columns([1.65,1],gap="large",vertical_alignment="center")
        with a:
            image = OUTPUTS / "day1_satellite_comparison.png"
            if image.is_file():
                st.image(str(image), width="stretch")
        with b:
            st.subheader("From observation to evidence")
            st.write("The study combines vegetation-index change analysis with a U-Net trained on NDVI-derived weak labels. "
                     "The agreement of the two methods identifies candidates for further investigation.")
            st.button("Inspect candidate hotspots", on_click=go, args=("Hotspots",), width="stretch")
            st.button("Review the methodology", on_click=go, args=("Analytics",), width="stretch")

    with st.expander("Case-study statistics and priority candidates"):
        df = pd.DataFrame(get_category_summary())
        df["Detection method"] = df["category"].map(LABELS)
        left, right = st.columns(2)
        with left:
            fig = px.bar(df, x="Detection method", y="hotspot_count", text_auto=True,
                         color="Detection method", color_discrete_map=COLORS,
                         title="Candidate hotspots by method", labels={"hotspot_count": "Hotspots"})
            fig.update_layout(showlegend=False)
            st.plotly_chart(chart_style(fig), width="stretch", theme=None)
        with right:
            fig = px.bar(df, x="Detection method", y="total_area_ha", text_auto=".2f",
                         color="Detection method", color_discrete_map=COLORS,
                         title="Candidate area (hectares)", labels={"total_area_ha": "Area (ha)"})
            fig.update_layout(showlegend=False)
            st.plotly_chart(chart_style(fig), width="stretch", theme=None)
        st.subheader("AI and vegetation-index agreement")
        comparison = get_comparison_statistics()
        cols = st.columns(3)
        for col, title, key in zip(cols, ["Both methods", "AI only", "NDVI only"],
                                    ["overlap_unfiltered", "ai_only_unfiltered", "ndvi_only_unfiltered"]):
            col.metric(title, f"{comparison[key]['area_ha']:,.2f} ha")
        st.caption("Pixel-level agreement before hotspot size filtering; not independent validation.")
        rows = get_priority_hotspots(limit=10)
        if rows:
            fields = ["hotspot_id", "area_ha", "mean_baseline_ndvi", "mean_recent_ndvi",
                      "mean_ndvi_change", "mean_ai_score", "centroid_lat", "centroid_lon"]
            table = pd.DataFrame(rows)[fields]
            table.columns = ["ID", "Area (ha)", "NDVI 2019", "NDVI 2026", "Change",
                             "AI score", "Latitude", "Longitude"]
            st.dataframe(table.round(4), width="stretch", hide_index=True)
        for limitation in summary["limitations"]:
            st.write(f"• {limitation}")
    st.button("Download research reports", on_click=go, args=("Reports",))
