
"""
ForestWatch-AI
Global Explorer - Updated Version
"""

import json
import os
import hmac
import time
import threading
from datetime import date

import folium
import numpy as np
import pandas as pd
import requests
import streamlit as st

from folium.plugins import Draw
from streamlit_folium import st_folium

import matplotlib.pyplot as plt

from global_analysis import run_global_analysis


DEFAULT_BBOX = [77.00, 10.04, 77.05, 10.09]


# ==========================================
# LOCATION SEARCH
# ==========================================

@st.cache_resource
def search_limiter():
    return {
        "lock": threading.Lock(),
        "last_request": 0.0
    }


@st.cache_data(ttl=86400, max_entries=200)
def search_location(query):

    query = " ".join(query.strip().split()).lower()

    if not query:
        return []

    limiter = search_limiter()

    with limiter["lock"]:

        elapsed = time.monotonic() - limiter["last_request"]

        if elapsed < 1.1:
            time.sleep(1.1 - elapsed)

        try:

            response = requests.get(
                "https://nominatim.openstreetmap.org/search",
                params={
                    "q": query,
                    "format": "jsonv2",
                    "limit": 10,
                    "addressdetails": 1,
                    "accept-language": "en"
                },
                headers={
                    "User-Agent": (
                        "ForestWatch-AI-Research/2.0 "
                        "(https://github.com/Nandanaaaah/ForestWatch-AI)"
                    )
                },
                timeout=20
            )

            response.raise_for_status()

            return response.json()

        finally:
            limiter["last_request"] = time.monotonic()


# ==========================================
# SESSION STATE
# ==========================================

def initialize_state():

    defaults = {
        "global_bbox": DEFAULT_BBOX.copy(),
        "global_center": [10.065, 77.025],
        "global_zoom": 12,
        "global_location": "Munnar, Kerala, India",
        "global_result": None,
        "global_metadata": None,
        "global_search_results": [],
        "global_map_version": 0,
        "global_last_drawing": None,
        "global_last_analysis": 0.0
    }

    for key, value in defaults.items():

        if key not in st.session_state:
            st.session_state[key] = value


# ==========================================
# PASSWORD AUTHENTICATION
# ==========================================

def access_allowed():

    password = os.getenv(
        "GLOBAL_EXPLORER_PASSWORD", ""
    )

    if not password:

        try:
            password = st.secrets[
                "global_explorer"
            ]["password"]

        except Exception:
            st.error(
                "Research password is not configured. "
                "Check your secrets.toml file."
            )
            return False

    password = str(password).strip()

    if not password:
        st.error("The configured password is empty.")
        return False

    entered = st.text_input(
        "Research access password",
        type="password",
        key="research_password",
        placeholder="Enter your private password"
    )

    if not entered:

        st.caption(
            "Enter your research password "
            "to unlock satellite analysis."
        )

        return False

    allowed = hmac.compare_digest(
        entered.strip().encode("utf-8"),
        password.encode("utf-8")
    )

    if allowed:

        st.success("Access granted.")

    else:

        st.error("Incorrect research password.")

    return allowed


# ==========================================
# SEARCH INTERFACE
# ==========================================

def render_location_search():

    st.markdown("### Find a place")

    st.caption(
        "Search using any place name. "
        "State and country are optional."
    )

    with st.form("global_location_search"):

        query = st.text_input(
            "Location",
            placeholder="munnar, wayanad, amazon, tokyo..."
        )

        submitted = st.form_submit_button(
            "Search location"
        )

    if submitted:

        normalized = " ".join(
            query.strip().split()
        ).lower()

        if not normalized:

            st.warning("Please enter a place name.")

        else:

            st.session_state.global_search_results = []

            try:

                with st.spinner("Finding locations..."):

                    results = search_location(
                        normalized
                    )

                st.session_state.global_search_results = (
                    results
                )

                if not results:

                    st.warning(
                        "No matching locations found. "
                        "Try an alternative spelling."
                    )

            except requests.RequestException:

                st.error(
                    "Location search is temporarily "
                    "unavailable. You can still "
                    "navigate the map manually."
                )

    results = st.session_state.global_search_results

    if results:

        index = st.selectbox(
            "Choose your location",
            options=list(range(len(results))),
            format_func=lambda i: results[i][
                "display_name"
            ]
        )

        if st.button("Go to location"):

            selected = results[index]

            lat = float(selected["lat"])
            lon = float(selected["lon"])

            if not (-84.975 <= lat <= 84.975):

                st.warning(
                    "This location is outside "
                    "the supported latitude range."
                )

                return

            st.session_state.global_center = [
                lat, lon
            ]

            st.session_state.global_zoom = 12

            st.session_state.global_location = (
                selected["display_name"]
            )

            st.session_state.global_bbox = [
                max(-180, lon - 0.025),
                lat - 0.025,
                min(180, lon + 0.025),
                lat + 0.025
            ]

            st.session_state.global_last_drawing = None

            st.session_state.global_map_version += 1

            st.rerun()

    st.caption(
        "Location search powered by "
        "OpenStreetMap Nominatim."
    )


# ==========================================
# INTERACTIVE WORLD MAP
# ==========================================

def render_map():

    st.markdown("### Define your study area")

    st.caption(
        "Move around the map or use the rectangle "
        "tool to select a custom study region."
    )

    west, south, east, north = (
        st.session_state.global_bbox
    )

    world_map = folium.Map(
        location=st.session_state.global_center,
        zoom_start=st.session_state.global_zoom,
        tiles="OpenStreetMap",
        control_scale=True
    )

    folium.TileLayer(
        tiles=(
            "https://server.arcgisonline.com/ArcGIS/rest/"
            "services/World_Imagery/MapServer/tile/"
            "{z}/{y}/{x}"
        ),
        attr="Esri World Imagery",
        name="Satellite basemap"
    ).add_to(world_map)

    folium.Rectangle(
        bounds=[
            [south, west],
            [north, east]
        ],
        color="#315B45",
        weight=2,
        fill=True,
        fill_opacity=0.12,
        tooltip="Selected study area"
    ).add_to(world_map)

    Draw(
        export=False,
        draw_options={
            "polyline": False,
            "polygon": False,
            "circle": False,
            "circlemarker": False,
            "marker": False,
            "rectangle": True
        },
        edit_options={
            "edit": False,
            "remove": False
        }
    ).add_to(world_map)

    folium.LayerControl().add_to(world_map)

    map_data = st_folium(
        world_map,
        height=480,
        use_container_width=True,
        returned_objects=[
            "last_active_drawing"
        ],
        key=(
            "global_selection_map_"
            + str(
                st.session_state.global_map_version
            )
        )
    )

    drawing = map_data.get(
        "last_active_drawing"
    )

    if drawing:

        signature = json.dumps(
            drawing,
            sort_keys=True
        )

        if (
            signature
            != st.session_state.global_last_drawing
        ):

            geometry = drawing.get(
                "geometry", {}
            )

            if geometry.get("type") == "Polygon":

                coordinates = geometry[
                    "coordinates"
                ][0]

                lons = [
                    point[0]
                    for point in coordinates
                ]

                lats = [
                    point[1]
                    for point in coordinates
                ]

                st.session_state.global_bbox = [
                    min(lons),
                    min(lats),
                    max(lons),
                    max(lats)
                ]

                st.session_state.global_location = (
                    "Custom map selection"
                )

                st.session_state.global_last_drawing = (
                    signature
                )

    st.write(
        "**Selected region:** "
        + st.session_state.global_location
    )

    west, south, east, north = (
        st.session_state.global_bbox
    )

    if (
        east - west > 0.2
        or north - south > 0.2
    ):

        st.warning(
            "Your selected region is too large. "
            "Draw a smaller rectangle."
        )

    with st.expander("Geographic coordinates"):

        st.write({
            "West": round(west, 6),
            "South": round(south, 6),
            "East": round(east, 6),
            "North": round(north, 6)
        })

    if st.button("Reset study area"):

        st.session_state.global_bbox = (
            DEFAULT_BBOX.copy()
        )

        st.session_state.global_center = [
            10.065, 77.025
        ]

        st.session_state.global_zoom = 12

        st.session_state.global_location = (
            "Munnar, Kerala, India"
        )

        st.session_state.global_last_drawing = None

        st.session_state.global_map_version += 1

        st.rerun()

    st.caption(
        "Basemap imagery is for navigation only. "
        "It does not represent the selected "
        "historical observation dates."
    )


# ==========================================
# OBSERVATION DATES
# ==========================================

def render_dates():

    st.markdown("### Observation periods")

    left, right = st.columns(2)

    with left:

        st.markdown("**Baseline period**")

        baseline_start = st.date_input(
            "Baseline start",
            value=date(2019, 1, 1),
            min_value=date(2017, 1, 1),
            max_value=date.today()
        )

        baseline_end = st.date_input(
            "Baseline end",
            value=date(2019, 1, 31),
            min_value=date(2017, 1, 1),
            max_value=date.today()
        )

    with right:

        st.markdown("**Recent period**")

        recent_start = st.date_input(
            "Recent start",
            value=date(2026, 1, 1),
            min_value=date(2017, 1, 1),
            max_value=date.today()
        )

        recent_end = st.date_input(
            "Recent end",
            value=date(2026, 1, 31),
            min_value=date(2017, 1, 1),
            max_value=date.today()
        )

    st.caption(
        "Choose similar seasons for better "
        "vegetation comparisons. Each observation "
        "window must be 90 days or less."
    )

    return (
        baseline_start,
        baseline_end,
        recent_start,
        recent_end
    )


# ==========================================
# INPUT VALIDATION
# ==========================================

def validate_selection(bbox, dates):

    west, south, east, north = bbox

    if not (
        -180 <= west < east <= 180
        and -85 <= south < north <= 85
    ):

        raise ValueError(
            "Invalid geographic boundary."
        )

    if (
        east - west > 0.2
        or north - south > 0.2
    ):

        raise ValueError(
            "Selected area is too large. "
            "Draw a smaller rectangle."
        )

    if (
        east - west < 0.001
        or north - south < 0.001
    ):

        raise ValueError(
            "Selected area is too small."
        )

    (
        baseline_start,
        baseline_end,
        recent_start,
        recent_end
    ) = dates

    if not (
        baseline_start <= baseline_end
        < recent_start <= recent_end
        <= date.today()
    ):

        raise ValueError(
            "Choose valid, non-overlapping "
            "observation periods."
        )

    if (
        (baseline_end - baseline_start).days > 90
        or (recent_end - recent_start).days > 90
    ):

        raise ValueError(
            "Observation windows must be "
            "90 days or less."
        )


# ==========================================
# SATELLITE ANALYSIS CACHE
# ==========================================

@st.cache_data(
    ttl=3600,
    max_entries=8,
    show_spinner=False
)
def cached_analysis(bbox, dates):

    return run_global_analysis(
        list(bbox),
        *dates,
        width=512,
        height=512
    )


# ==========================================
# ANALYSIS RESULTS
# ==========================================

def render_results(result, metadata):

    stats = result["statistics"]

    st.divider()

    st.markdown("## Regional analysis")

    st.write(metadata["location"])

    st.caption(
        f"Baseline: {metadata['baseline_start']} "
        f"to {metadata['baseline_end']} | "
        f"Recent: {metadata['recent_start']} "
        f"to {metadata['recent_end']}"
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Study area",
        f"{stats['total_area_km2']:.2f} km²"
    )

    b.metric(
        "Comparable coverage",
        f"{stats['comparable_percentage']:.2f}%"
    )

    c.metric(
        "Candidate loss",
        f"{stats['candidate_loss_ha']:.2f} ha"
    )

    d.metric(
        "Hotspots",
        stats["hotspot_count"]
    )

    if stats["comparable_percentage"] < 70:

        st.warning(
            "Low comparable coverage. "
            "Interpret the results with caution."
        )

    tabs = st.tabs([
        "Satellite imagery",
        "Vegetation index",
        "Change detection",
        "Hotspot map",
        "Download report"
    ])

    # --------------------------------------
    # SATELLITE IMAGERY
    # --------------------------------------

    with tabs[0]:

        left, right = st.columns(2)

        left.image(
            result["before_rgb"],
            caption="Baseline satellite imagery",
            width="stretch"
        )

        right.image(
            result["after_rgb"],
            caption="Recent satellite imagery",
            width="stretch"
        )

        st.caption(
            "Source: Copernicus Sentinel-2 L2A."
        )

    # --------------------------------------
    # NDVI ANALYSIS
    # --------------------------------------

    with tabs[1]:

        left, right = st.columns(2)

        left.metric(
            "Baseline mean NDVI",
            f"{stats['mean_ndvi_before']:.4f}"
        )

        right.metric(
            "Recent mean NDVI",
            f"{stats['mean_ndvi_after']:.4f}",
            delta=(
                f"{stats['mean_ndvi_change']:.4f}"
            )
        )

        fig, axes = plt.subplots(
            1, 2,
            figsize=(12, 6)
        )

        for ax, key, title in zip(
            axes,
            ["ndvi_before", "ndvi_after"],
            ["Baseline NDVI", "Recent NDVI"]
        ):

            image = ax.imshow(
                result[key],
                cmap="RdYlGn",
                vmin=0,
                vmax=1
            )

            ax.set_title(title)
            ax.axis("off")

        fig.colorbar(
            image,
            ax=axes.tolist(),
            shrink=0.7
        )

        st.pyplot(fig)

        plt.close(fig)

        st.caption(
            "Higher NDVI generally indicates "
            "greener vegetation."
        )

    # --------------------------------------
    # VEGETATION CHANGE
    # --------------------------------------

    with tabs[2]:

        left, middle, right = st.columns(3)

        left.metric(
            "Vegetation decline",
            f"{stats['vegetation_loss_ha']:.2f} ha"
        )

        middle.metric(
            "Vegetation increase",
            f"{stats['vegetation_gain_ha']:.2f} ha"
        )

        right.metric(
            "Stable index",
            f"{stats['stable_area_ha']:.2f} ha"
        )

        fig, axes = plt.subplots(
            1, 2,
            figsize=(12, 6)
        )

        image = axes[0].imshow(
            result["change"],
            cmap="RdYlGn",
            vmin=-0.5,
            vmax=0.5
        )

        axes[0].set_title("NDVI change")

        fig.colorbar(
            image,
            ax=axes[0],
            shrink=0.7
        )

        axes[1].imshow(
            result["after_rgb"]
        )

        overlay = np.zeros(
            (
                *result["candidate_mask"].shape,
                4
            )
        )

        overlay[
            result["candidate_mask"]
        ] = [0.8, 0.15, 0.1, 0.85]

        axes[1].imshow(overlay)

        axes[1].set_title(
            "Candidate vegetation loss"
        )

        for ax in axes:
            ax.axis("off")

        st.pyplot(fig)

        plt.close(fig)

        st.caption(
            "Red indicates vegetation decline. "
            "Green indicates vegetation increase."
        )

    # --------------------------------------
    # HOTSPOT MAP
    # --------------------------------------

    with tabs[3]:

        west, south, east, north = (
            metadata["bbox"]
        )

        hotspot_map = folium.Map(
            location=[
                (south + north) / 2,
                (west + east) / 2
            ],
            tiles="OpenStreetMap"
        )

        hotspot_map.fit_bounds([
            [south, west],
            [north, east]
        ])

        folium.Rectangle(
            bounds=[
                [south, west],
                [north, east]
            ],
            color="#315B45",
            fill=False
        ).add_to(hotspot_map)

        for hotspot in result["hotspots"][:500]:

            folium.CircleMarker(
                location=[
                    hotspot["latitude"],
                    hotspot["longitude"]
                ],
                radius=5,
                color="#A64B38",
                fill=True,
                fill_opacity=0.8,
                tooltip=(
                    f"Hotspot "
                    f"{hotspot['hotspot_id']} | "
                    f"{hotspot['area_ha']:.2f} ha"
                ),
                popup=(
                    f"Area: "
                    f"{hotspot['area_ha']:.2f} ha"
                    f"<br>Mean NDVI change: "
                    f"{hotspot['mean_ndvi_change']:.4f}"
                )
            ).add_to(hotspot_map)

        st_folium(
            hotspot_map,
            height=450,
            use_container_width=True,
            returned_objects=[],
            key="global_results_map"
        )

        st.caption(
            "Markers represent hotspot centroids, "
            "not exact boundaries. Up to 500 "
            "largest hotspots are displayed."
        )

        if result["hotspots"]:

            st.dataframe(
                pd.DataFrame(
                    result["hotspots"]
                ),
                hide_index=True
            )

        else:

            st.info(
                "No candidate hotspots detected."
            )

    # --------------------------------------
    # REPORT DOWNLOADS
    # --------------------------------------

    with tabs[4]:

        report = {
            "metadata": metadata,
            "statistics": stats,
            "hotspots": result["hotspots"],
            "method": (
                "NDVI threshold-based detection"
            ),
            "independent_confirmation": False,
            "limitations": [
                "Vegetation loss is not confirmed "
                "deforestation.",

                "Seasonal and agricultural changes "
                "may affect NDVI.",

                "Thresholds are not globally validated.",

                "Observation windows may contain "
                "multiple dates.",

                "Pixel resolution depends on "
                "study area dimensions."
            ]
        }

        st.download_button(
            "Download analysis report (JSON)",
            data=json.dumps(
                report,
                indent=4
            ),
            file_name="forestwatch_analysis.json",
            mime="application/json"
        )

        hotspot_columns = [
            "hotspot_id",
            "latitude",
            "longitude",
            "pixels",
            "area_ha",
            "mean_ndvi_change"
        ]

        hotspot_table = pd.DataFrame(
            result["hotspots"],
            columns=hotspot_columns
        )

        st.download_button(
            "Download hotspot data (CSV)",
            data=hotspot_table.to_csv(
                index=False
            ),
            file_name="forestwatch_hotspots.csv",
            mime="text/csv"
        )

    st.caption(
        "Research prototype. Detected vegetation-loss "
        "candidates require independent verification."
    )


# ==========================================
# MAIN GLOBAL EXPLORER PAGE
# ==========================================

def render():

    initialize_state()

    st.markdown(
        "## Explore the changing Earth"
    )

    st.write(
        "Select a region anywhere within supported "
        "satellite coverage and investigate "
        "vegetation change over time."
    )

    render_location_search()

    render_map()

    dates = render_dates()

    st.divider()

    st.markdown("### Run satellite analysis")

    allowed = access_allowed()

    analyse_clicked = st.button(
        "Analyse selected region",
        type="primary",
        disabled=not allowed,
        use_container_width=True
    )

    if analyse_clicked and allowed:

        bbox = (
            st.session_state.global_bbox.copy()
        )

        try:

            validate_selection(
                bbox,
                dates
            )

            elapsed = (
                time.monotonic()
                - st.session_state.global_last_analysis
            )

            if elapsed < 15:

                st.warning(
                    "Please wait 15 seconds "
                    "between analysis requests."
                )

            else:

                st.session_state.global_last_analysis = (
                    time.monotonic()
                )

                with st.spinner(
                    "Retrieving satellite imagery "
                    "and analysing vegetation change..."
                ):

                    result = cached_analysis(
                        tuple(bbox),
                        tuple(dates)
                    )

                st.session_state.global_result = (
                    result
                )

                st.session_state.global_metadata = {
                    "location": (
                        st.session_state.global_location
                    ),
                    "bbox": bbox,
                    "baseline_start": str(dates[0]),
                    "baseline_end": str(dates[1]),
                    "recent_start": str(dates[2]),
                    "recent_end": str(dates[3]),
                    "source": "Sentinel-2 L2A",
                    "grid": "512 x 512"
                }

                st.success(
                    "Regional analysis completed."
                )

        except ValueError as error:

            st.error(str(error))

        except Exception:

            st.error(
                "Satellite analysis failed. "
                "Check API availability, credentials, "
                "quota and observation dates."
            )

    if (
        allowed
        and st.session_state.global_result is not None
    ):

        st.caption(
            "Results below belong to the last "
            "successfully completed analysis."
        )

        render_results(
            st.session_state.global_result,
            st.session_state.global_metadata
        )
