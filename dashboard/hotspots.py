
"""
ForestWatch-AI - Interactive Hotspot Explorer
"""

import json

import folium
import pandas as pd
import streamlit as st

from streamlit_folium import st_folium

from backend import (
    get_hotspots,
    get_category_summary,
    get_hotspot_geojson
)


CATEGORY_LABELS = {
    "both_methods": "Both Methods - Priority",
    "ai_only": "AI Only",
    "ndvi_only": "NDVI Only"
}

CATEGORY_COLORS = {
    "both_methods": "#EF4444",
    "ai_only": "#F59E0B",
    "ndvi_only": "#3B82F6"
}

AOI_BOUNDS = [
    [-11.07870, -63.04507],
    [-10.97892, -62.91043]
]

MAP_CENTER = [-11.02881, -62.97775]


def style_feature(feature):

    category = feature["properties"]["category"]

    color = CATEGORY_COLORS.get(
        category, "#999999"
    )

    return {
        "fillColor": color,
        "color": color,
        "weight": 1.5,
        "fillOpacity": 0.65
    }


def highlight_feature(feature):

    return {
        "weight": 3,
        "color": "#FFFFFF",
        "fillOpacity": 0.85
    }


def create_map(geojson_data):

    hotspot_map = folium.Map(
        location=MAP_CENTER,
        zoom_start=12,
        tiles=None,
        control_scale=True
    )

    # Street basemap

    folium.TileLayer(
        "OpenStreetMap",
        name="Street Map"
    ).add_to(hotspot_map)

    # Satellite basemap

    folium.TileLayer(
        tiles=(
            "https://server.arcgisonline.com/ArcGIS/"
            "rest/services/World_Imagery/MapServer/"
            "tile/{z}/{y}/{x}"
        ),
        attr=(
            "Esri, Maxar, Earthstar Geographics "
            "and GIS User Community"
        ),
        name="Satellite Basemap",
        overlay=False,
        control=True
    ).add_to(hotspot_map)

    # Study area boundary

    folium.Rectangle(
        bounds=AOI_BOUNDS,
        color="#52C98B",
        weight=2,
        fill=False,
        dash_array="8",
        tooltip="ForestWatch Study Area"
    ).add_to(hotspot_map)

    # Add individual detection categories

    for category, label in CATEGORY_LABELS.items():

        features = [
            feature
            for feature in geojson_data["features"]
            if feature["properties"]["category"]
            == category
        ]

        if not features:
            continue

        layer = folium.FeatureGroup(
            name=label,
            show=True
        )

        collection = {
            "type": "FeatureCollection",
            "features": features
        }

        folium.GeoJson(
            collection,
            style_function=style_feature,
            highlight_function=highlight_feature,
            tooltip=folium.GeoJsonTooltip(
                fields=[
                    "hotspot_id",
                    "area_ha",
                    "mean_ndvi_change",
                    "mean_ai_score"
                ],
                aliases=[
                    "Hotspot ID:",
                    "Area (ha):",
                    "NDVI change:",
                    "AI score:"
                ],
                localize=True,
                sticky=False
            ),
            popup=folium.GeoJsonPopup(
                fields=[
                    "hotspot_id",
                    "category",
                    "pixels",
                    "area_ha",
                    "mean_baseline_ndvi",
                    "mean_recent_ndvi",
                    "mean_ndvi_change",
                    "mean_ai_score",
                    "unknown_reference_fraction",
                    "ndvi_increased_fraction",
                    "status"
                ],
                aliases=[
                    "Hotspot ID:",
                    "Detection category:",
                    "Pixel count:",
                    "Area (ha):",
                    "NDVI 2019:",
                    "NDVI 2026:",
                    "NDVI change:",
                    "AI score:",
                    "Unknown reference fraction:",
                    "NDVI increased fraction:",
                    "Status:"
                ],
                localize=True
            )
        ).add_to(layer)

        layer.add_to(hotspot_map)

    folium.LayerControl(
        collapsed=False
    ).add_to(hotspot_map)

    hotspot_map.fit_bounds(AOI_BOUNDS)

    return hotspot_map


def render():

    st.subheader("Geographic Hotspot Explorer")

    st.write(
        "Explore vegetation-change candidates "
        "identified through NDVI analysis and "
        "U-Net predictions."
    )

    # Category statistics

    categories = get_category_summary()

    category_lookup = {
        row["category"]: row
        for row in categories
    }

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Priority Candidates",
        category_lookup.get(
            "both_methods", {}
        ).get("hotspot_count", 0)
    )

    c2.metric(
        "AI-only Candidates",
        category_lookup.get(
            "ai_only", {}
        ).get("hotspot_count", 0)
    )

    c3.metric(
        "NDVI-only Candidates",
        category_lookup.get(
            "ndvi_only", {}
        ).get("hotspot_count", 0)
    )

    st.divider()

    # User filters

    st.markdown("### Filter Hotspots")

    left, right = st.columns(2)

    with left:

        selected = st.selectbox(
            "Detection method",
            options=[
                "both_methods",
                "all",
                "ai_only",
                "ndvi_only"
            ],
            format_func=lambda value: (
                "All detection methods"
                if value == "all"
                else CATEGORY_LABELS[value]
            )
        )

    with right:

        minimum_area = st.number_input(
            "Minimum hotspot area (hectares)",
            min_value=0.0,
            value=0.0,
            step=0.1
        )

    category = (
        None if selected == "all" else selected
    )

    hotspots = get_hotspots(
        category=category,
        min_area=minimum_area
    )

    geojson_data = get_hotspot_geojson(
        category=category,
        min_area=minimum_area
    )

    total_area = sum(
        row["area_ha"]
        for row in hotspots
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Matching Hotspots",
        f"{len(hotspots):,}"
    )

    c2.metric(
        "Matching Candidate Area",
        f"{total_area:,.2f} ha"
    )

    # Interactive map

    st.markdown("### Interactive Geographic Map")

    st.caption(
        "Red: both methods | "
        "Orange: AI only | "
        "Blue: NDVI only"
    )

    if not hotspots:

        st.info(
            "No hotspots match the selected filters."
        )

        return

    hotspot_map = create_map(geojson_data)

    st_folium(
        hotspot_map,
        height=600,
        use_container_width=True,
        returned_objects=[],
        key=f"hotspot_map_{selected}_{minimum_area}"
    )

    st.caption(
        "Click a polygon to inspect its statistics. "
        "The satellite basemap is contextual imagery, "
        "not necessarily from our 2019 or 2026 "
        "observation dates."
    )

    st.warning(
        "These polygons are unverified vegetation-change "
        "candidates. Agreement between AI and NDVI does "
        "not constitute independent confirmation."
    )

    # Individual hotspot inspection

    st.divider()
    st.markdown("### Inspect Individual Hotspot")

    hotspot_lookup = {
        row["hotspot_id"]: row
        for row in hotspots
    }

    selected_id = st.selectbox(
        "Select hotspot",
        options=list(hotspot_lookup.keys()),
        format_func=lambda value: (
            f"Hotspot {value} | "
            f"{hotspot_lookup[value]['area_ha']:.2f} ha"
        )
    )

    hotspot = hotspot_lookup[selected_id]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Area",
        f"{hotspot['area_ha']:.2f} ha"
    )

    c2.metric(
        "NDVI 2019",
        f"{hotspot['mean_baseline_ndvi']:.3f}"
    )

    c3.metric(
        "NDVI 2026",
        f"{hotspot['mean_recent_ndvi']:.3f}"
    )

    c4.metric(
        "NDVI Change",
        f"{hotspot['mean_ndvi_change']:+.3f}"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Mean AI Score",
        f"{hotspot['mean_ai_score']:.3f}"
    )

    c2.metric(
        "Unknown Reference",
        f"{hotspot['unknown_reference_fraction'] * 100:.2f}%"
    )

    c3.metric(
        "NDVI Increased",
        f"{hotspot['ndvi_increased_fraction'] * 100:.2f}%"
    )

    st.write(
        "Detection category:",
        CATEGORY_LABELS[hotspot["category"]]
    )

    st.write(
        "Latitude:",
        round(hotspot["centroid_lat"], 6)
    )

    st.write(
        "Longitude:",
        round(hotspot["centroid_lon"], 6)
    )

    st.caption(
        "Status: Candidate - independent validation pending"
    )

    # Hotspot table

    st.divider()
    st.markdown("### Filtered Hotspot Records")

    df = pd.DataFrame(hotspots)

    df = df.drop(
        columns=["geometry_json"],
        errors="ignore"
    )

    st.dataframe(
        df.round(5),
        width="stretch",
        hide_index=True
    )

    # Download filtered records

    st.markdown("### Export Selected Results")

    left, right = st.columns(2)

    with left:

        st.download_button(
            "Download CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="forestwatch_filtered_hotspots.csv",
            mime="text/csv"
        )

    with right:

        st.download_button(
            "Download GeoJSON",
            data=json.dumps(
                geojson_data,
                ensure_ascii=False
            ).encode("utf-8"),
            file_name="forestwatch_filtered_hotspots.geojson",
            mime="application/geo+json"
        )
