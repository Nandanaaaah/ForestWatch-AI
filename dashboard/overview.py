
"""
ForestWatch-AI - Dashboard Overview
"""

from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px

from backend import (
    get_dashboard_summary,
    get_category_summary,
    get_priority_hotspots,
    get_comparison_statistics
)

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"

COLORS = {
    "Both methods": "#52C98B",
    "AI only": "#E5A34B",
    "NDVI only": "#579BE5"
}

LABELS = {
    "both_methods": "Both methods",
    "ai_only": "AI only",
    "ndvi_only": "NDVI only"
}


def render():

    summary = get_dashboard_summary()
    categories = get_category_summary()
    comparison = get_comparison_statistics()

    st.subheader("Environmental Monitoring Overview")

    st.caption(
        "RondÃ´nia, Brazil | Sentinel-2 L2A | "
        "2019â€“2026"
    )

    # Main statistics

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Study Area",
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

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Comparable Area",
        f"{summary['valid_area_km2']:.2f} kmÂ²"
    )

    c2.metric(
        "AI Candidate Area",
        f"{summary['ai_candidate_area_ha']:,.2f} ha"
    )

    c3.metric(
        "Weak-label Test F1",
        f"{summary['test_f1'] * 100:.2f}%"
    )

    st.caption(
        "Model performance is measured against "
        "NDVI-derived weak labels, not verified "
        "deforestation ground truth."
    )

    # Satellite comparison

    st.divider()
    st.subheader("Satellite Observations")

    image = OUTPUTS / "day1_satellite_comparison.png"

    if image.exists():

        st.image(
            str(image),
            caption=(
                "Sentinel-2 observations: "
                "29 August 2019 and 28 September 2026"
            ),
            width="stretch"
        )

    else:
        st.warning("Satellite comparison unavailable.")

    # Hotspot charts

    st.divider()
    st.subheader("Hotspot Distribution")

    df = pd.DataFrame(categories)

    df["Detection Method"] = df["category"].map(
        LABELS
    )

    left, right = st.columns(2)

    with left:

        fig = px.pie(
            df,
            names="Detection Method",
            values="hotspot_count",
            hole=0.65,
            color="Detection Method",
            color_discrete_map=COLORS,
            title="Hotspots by Detection Method"
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend_orientation="h",
            height=370
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with right:

        fig = px.bar(
            df,
            x="Detection Method",
            y="total_area_ha",
            color="Detection Method",
            color_discrete_map=COLORS,
            text_auto=".2f",
            title="Candidate Area by Method",
            labels={
                "total_area_ha": "Area (hectares)"
            }
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            height=370
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    # Detection comparison

    st.divider()
    st.subheader("AI and NDVI Agreement")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Both Methods",
        f"{comparison['overlap_unfiltered']['area_ha']:.2f} ha"
    )

    c2.metric(
        "AI Only",
        f"{comparison['ai_only_unfiltered']['area_ha']:,.2f} ha"
    )

    c3.metric(
        "NDVI Only",
        f"{comparison['ndvi_only_unfiltered']['area_ha']:.2f} ha"
    )

    st.caption(
        "These values represent pixel-level agreement "
        "before spatial hotspot filtering."
    )

    st.warning(
        "Agreement between AI and NDVI is not independent "
        "confirmation because the AI model was trained "
        "using NDVI-derived weak labels."
    )

    # Priority hotspots

    st.divider()
    st.subheader("Top 10 Priority Hotspots")

    st.caption(
        "Candidates detected by both methods, "
        "ranked by geographic area."
    )

    hotspots = get_priority_hotspots(limit=10)

    if hotspots:

        table = pd.DataFrame(hotspots)

        table = table[[
            "hotspot_id",
            "area_ha",
            "mean_baseline_ndvi",
            "mean_recent_ndvi",
            "mean_ndvi_change",
            "mean_ai_score",
            "centroid_lat",
            "centroid_lon"
        ]]

        table.columns = [
            "Hotspot ID",
            "Area (ha)",
            "NDVI 2019",
            "NDVI 2026",
            "NDVI Change",
            "AI Score",
            "Latitude",
            "Longitude"
        ]

        st.dataframe(
            table.round(4),
            width="stretch",
            hide_index=True
        )

    else:
        st.info("No priority hotspots available.")

    # Research limitations

    st.divider()

    with st.expander("Scientific Limitations"):

        for limitation in summary["limitations"]:
            st.write(f"- {limitation}")

    st.caption(
        "ForestWatch-AI is an experimental satellite-based "
        "vegetation change monitoring system."
    )

