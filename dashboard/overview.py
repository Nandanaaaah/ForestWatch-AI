"""Editorial homepage and archived study overview."""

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


def chart_style(fig, height=330):
    fig.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font_color="#203B2B",
                      font_family="Arial", height=height,
                      margin=dict(l=12, r=12, t=45, b=12))
    return fig


def render():
    with st.container(key="home_hero"):
        left, right = st.columns([1, 1.05], gap="large", vertical_alignment="center")
        with left:
            st.markdown(
                '<div class="hero-copy"><p class="eyebrow">Earth observation · Vegetation monitoring</p>'
                '<h1>Our planet.<br><em>A changing<br>landscape.</em></h1>'
                '<p class="hero-deck">Look closer at the world’s forests. '
                'Explore satellite observations, compare vegetation over time and '
                'identify places that may need further investigation.</p></div>',
                unsafe_allow_html=True)
            st.button("Explore the planet  ↗", type="primary", on_click=go, args=("Explore",))
            st.button("View the Brazil case study", on_click=go, args=("Imagery",))
        with right:
            with st.container(key="hero_photo"):
                if PHOTO.is_file():
                    photo_data = base64.b64encode(PHOTO.read_bytes()).decode("ascii")
                    st.markdown(
                        f'<figure class="hero-figure"><img src="data:image/jpeg;base64,{photo_data}" '
                        'alt="Aerial photograph of the Amazon River winding past dense rainforest in Brazil">'
                        '<figcaption class="photo-credit">Amazon River, Brazil · '
                        '<a href="https://www.pexels.com/photo/aerial-view-of-amazon-river-bend-with-lush-rainforest-29759408/" '
                        'target="_blank" rel="noopener noreferrer">Gustavo Denuncio / Pexels</a></figcaption></figure>',
                        unsafe_allow_html=True)
                else:
                    st.info("The homepage photograph is unavailable.")

    st.divider()
    st.markdown('<p class="eyebrow">The original research</p>', unsafe_allow_html=True)
    st.header("A study in Rondônia, Brazil.")
    st.write("Sentinel-2 observations from 29 August 2019 and 28 September 2026. "
             "This regional study is the foundation of ForestWatch-AI.")
    if not (ROOT / "database" / "forestwatch.db").exists():
        st.info("The research archive is unavailable. You can still use Global Explorer.")
        return
    from backend import (get_dashboard_summary, get_category_summary, get_priority_hotspots,
                         get_comparison_statistics)

    summary = get_dashboard_summary()
    cols = st.columns(4)
    cols[0].metric("Study area", f"{summary['total_area_km2']:.2f} km²")
    cols[1].metric("Candidate hotspots", f"{summary['total_hotspots']:,}")
    cols[2].metric("Priority candidates", f"{summary['priority_hotspots']:,}")
    cols[3].metric("Priority candidate area", f"{summary['priority_area_ha']:.2f} ha")
    st.markdown(
        '<div class="editorial-note"><strong>Interpretation:</strong> candidate vegetation change '
        'is not independently confirmed deforestation. AI and NDVI agreement is not independent '
        'validation because the model learned from NDVI-derived labels.</div>',
        unsafe_allow_html=True)

    st.subheader("The original satellite observations")
    image = OUTPUTS / "day1_satellite_comparison.png"
    if image.is_file():
        st.image(str(image), caption="Sentinel-2 L2A · original research imagery, not the homepage photograph",
                 width="stretch")
    st.button("Compare imagery", on_click=go, args=("Imagery",))

    st.divider()
    st.subheader("How the landscape changed")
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
    st.caption("Pixel-level agreement before hotspot size filtering.")
    st.subheader("Largest priority candidates")
    rows = get_priority_hotspots(limit=10)
    if rows:
        fields = ["hotspot_id", "area_ha", "mean_baseline_ndvi", "mean_recent_ndvi",
                  "mean_ndvi_change", "mean_ai_score", "centroid_lat", "centroid_lon"]
        table = pd.DataFrame(rows)[fields]
        table.columns = ["ID", "Area (ha)", "NDVI 2019", "NDVI 2026", "Change",
                         "AI score", "Latitude", "Longitude"]
        st.dataframe(table.round(4), width="stretch", hide_index=True)
    st.button("Open hotspot explorer", on_click=go, args=("Hotspots",))
    with st.expander("Scientific limitations"):
        for limitation in summary["limitations"]:
            st.write(f"• {limitation}")
