"""Live Sentinel-2 explorer. Archive U-Net scores are not used here."""

import json
import logging
import sqlite3
import threading
import time
from datetime import date
from math import isfinite

import folium
import numpy as np
from matplotlib import colormaps
import pandas as pd
import requests
import streamlit as st
from folium.plugins import Draw
from matplotlib.figure import Figure
from pyproj import Geod
from streamlit_folium import st_folium

from global_analysis import run_global_analysis
from satellite_api import SatelliteAPIError, load_credentials
from analysis_quota import (DAILY_LIMIT, SESSION_LIMIT, COOLDOWN_SECONDS,
                            QuotaExceeded, remaining, reserve, utc_day)
from dashboard.map_assets import bundle_map

DEFAULT_BBOX = [77.00, 10.04, 77.05, 10.09]
GEOD = Geod(ellps="WGS84")
GRID_SIZE = 512
LIMITATIONS = [
    "Candidates indicate changes in vegetation greenness, not confirmed deforestation.",
    "Seasonality, agriculture, fire, cloud and atmospheric effects can change NDVI.",
    "Thresholds are heuristic and have not been globally calibrated.",
    "Each observation window may contain multiple acquisition dates.",
    "Pixel size depends on the selected extent. Small changes may be missed or filtered.",
]


@st.cache_resource
def service_limits():
    # Shared across sessions in this running app process.
    return {"search_lock": threading.Lock(), "last_search": 0.0,
            "analysis_lock": threading.Lock(), "last_analysis": 0.0}


def normalize_query(query):
    return " ".join(query.strip().split()).casefold()


@st.cache_data(ttl=86400, max_entries=200, show_spinner=False)
def search_location(query):
    query = normalize_query(query)
    if not query:
        return []
    limiter = service_limits()
    with limiter["search_lock"]:
        remaining = 1.1 - (time.monotonic() - limiter["last_search"])
        if remaining > 0:
            time.sleep(remaining)
        try:
            response = requests.get(
                "https://nominatim.openstreetmap.org/search",
                params={"q": query, "format": "jsonv2", "limit": 10,
                        "addressdetails": 1, "accept-language": "en"},
                headers={"User-Agent": "ForestWatch-AI-Research/2.0 (https://github.com/Nandanaaaah/ForestWatch-AI)"},
                timeout=20,
            )
            response.raise_for_status()
            rows = response.json()
            return rows if isinstance(rows, list) else []
        finally:
            limiter["last_search"] = time.monotonic()


def initialize_state():
    defaults = {
        "global_bbox": DEFAULT_BBOX.copy(),
        "global_location": "Munnar, Kerala, India",
        "global_result": None, "global_metadata": None,
        "global_search_results": [], "global_map_version": 0,
        "global_last_drawing": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def validate_bbox(bbox):
    west, south, east, north = bbox
    if not all(isfinite(v) for v in bbox) or not (
        -180 <= west < east <= 180 and -85 <= south < north <= 85
    ):
        raise ValueError("Choose a valid rectangle within the supported latitude range.")
    if east - west > .2 or north - south > .2:
        raise ValueError("Study area too large. Draw a rectangle at most 0.2° wide and high.")
    if east - west < .001 or north - south < .001:
        raise ValueError("Study area too small. Choose at least 0.001° on each side.")


def set_area(bbox, location):
    validate_bbox(bbox)
    st.session_state.global_bbox = list(bbox)
    st.session_state.global_location = location
    st.session_state.global_map_version += 1
    st.session_state.global_last_drawing = None


def bbox_area(bbox):
    w, s, e, n = bbox
    area, _ = GEOD.polygon_area_perimeter([w, e, e, w], [s, s, n, n])
    return abs(area) / 1e6


def render_location_search():
    st.subheader("Location")
    with st.form("global_location_search"):
        query = st.text_input("Place name", placeholder="Search any place…", max_chars=100)
        submitted = st.form_submit_button("Search", width="stretch")
    if submitted:
        normalized = normalize_query(query)
        st.session_state.global_search_results = []
        if not normalized:
            st.warning("Enter a place name.")
        else:
            try:
                with st.spinner("Searching OpenStreetMap…"):
                    st.session_state.global_search_results = search_location(normalized)
                if not st.session_state.global_search_results:
                    st.info("No locations found. Try another name or navigate the map.")
            except (requests.RequestException, ValueError):
                st.warning("Place search is temporarily unavailable. You can still use the map or coordinates.")
    results = st.session_state.global_search_results
    if results:
        index = st.selectbox("Matching locations", range(len(results)),
                             format_func=lambda i: results[i].get("display_name", "Unnamed location"))
        if st.button("Go to location", width="stretch"):
            try:
                selected = results[index]
                lat, lon = float(selected["lat"]), float(selected["lon"])
                if not (-84.975 <= lat <= 84.975 and -180 <= lon <= 180):
                    raise ValueError("This location is outside the supported latitude range.")
                set_area([max(-180, lon - .025), lat - .025,
                          min(180, lon + .025), lat + .025],
                         selected.get("display_name", "Selected location"))
                st.rerun()
            except (ValueError, KeyError) as exc:
                st.warning(str(exc))
    st.caption("Search by place name. © OpenStreetMap contributors.")


def render_coordinates():
    with st.expander("Enter coordinates manually"):
        w, s, e, n = st.session_state.global_bbox
        # Use a versioned widget key so new map selections update the fields.
        version = st.session_state.global_map_version
        with st.form(f"bounds_form_{version}"):
            left, right = st.columns(2)
            west = left.number_input("West longitude", -180., 180., float(w), format="%.6f")
            east = right.number_input("East longitude", -180., 180., float(e), format="%.6f")
            south = left.number_input("South latitude", -85., 85., float(s), format="%.6f")
            north = right.number_input("North latitude", -85., 85., float(n), format="%.6f")
            if st.form_submit_button("Apply coordinates"):
                try:
                    set_area([west, south, east, north], "Custom coordinates")
                    st.rerun()
                except ValueError as exc:
                    st.warning(str(exc))


def render_map():
    st.subheader("Study area")
    st.caption("Draw a rectangle on the map, or enter coordinates.")
    w, s, e, n = st.session_state.global_bbox
    m = folium.Map(location=[(s+n)/2, (w+e)/2], zoom_start=12,
                   tiles="OpenStreetMap", control_scale=True)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery; Esri, Maxar, Earthstar Geographics and GIS User Community",
        name="Satellite basemap",
    ).add_to(m)
    folium.Rectangle([[s, w], [n, e]], color="#31583D", weight=2, fill=True,
                     fill_opacity=.12, tooltip="Selected study area").add_to(m)
    draw = Draw(export=False, draw_options={"polyline": False, "polygon": False, "circle": False,
         "circlemarker": False, "marker": False, "rectangle": True},
         edit_options={"edit": False, "remove": False})
    bundle_map(m, draw)
    draw.add_to(m)
    folium.LayerControl().add_to(m)
    m.fit_bounds([[s, w], [n, e]], max_zoom=14)
    map_data = st_folium(m, height=655, use_container_width=True,
                         returned_objects=["last_active_drawing"],
                         key=f"global_selection_map_{st.session_state.global_map_version}") or {}
    drawing = map_data.get("last_active_drawing")
    if drawing:
        signature = json.dumps(drawing, sort_keys=True)
        if signature != st.session_state.global_last_drawing:
            st.session_state.global_last_drawing = signature
            try:
                geometry = drawing["geometry"]
                if geometry.get("type") == "Polygon":
                    points = geometry["coordinates"][0]
                    lons, lats = zip(*[(float(p[0]), float(p[1])) for p in points])
                    set_area([min(lons), min(lats), max(lons), max(lats)], "Custom map selection")
                    st.rerun()
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                st.warning(f"Selection not applied: {exc}")
    st.markdown(f"**Selected region:** {st.session_state.global_location}")
    st.caption(f"{bbox_area(st.session_state.global_bbox):,.2f} km² · Basemap is contextual, not historical imagery.")
    render_coordinates()
    if st.button("Reset to Munnar"):
        set_area(DEFAULT_BBOX, "Munnar, Kerala, India")
        st.rerun()


def render_dates():
    st.subheader("Observation dates")
    today = date.today()
    recent_year = today.year if today >= date(today.year, 2, 1) else today.year - 1
    left, right = st.columns(2)
    with left:
        start = st.date_input("Baseline start", date(2019, 1, 1),
                              min_value=date(2017, 1, 1), max_value=today, key="baseline_start")
        end = st.date_input("Baseline end", date(2019, 1, 31),
                            min_value=date(2017, 1, 1), max_value=today, key="baseline_end")
    with right:
        recent_start = st.date_input("Recent start", date(recent_year, 1, 1),
                                     min_value=date(2017, 1, 1), max_value=today, key="recent_start")
        recent_end = st.date_input("Recent end", date(recent_year, 1, 31),
                                   min_value=date(2017, 1, 1), max_value=today, key="recent_end")
    st.caption("Choose similar seasons. Each period may span up to 90 days and combine multiple acquisitions.")
    return start, end, recent_start, recent_end


def validate_selection(bbox, dates):
    validate_bbox(bbox)
    start, end, later_start, later_end = dates
    if not (date(2017, 1, 1) <= start <= end < later_start <= later_end <= date.today()):
        raise ValueError("Choose valid, non-overlapping periods, with the baseline before the recent period.")
    if (end-start).days > 90 or (later_end-later_start).days > 90:
        raise ValueError("Observation windows must be 90 days or less.")


def credentials_ready():
    try:
        load_credentials()
        return True
    except SatelliteAPIError:
        return False


def session_remaining():
    day = utc_day()
    if st.session_state.get("quota_day") != day:
        st.session_state.quota_day = day
        st.session_state.quota_attempts = 0
    return max(0, SESSION_LIMIT - st.session_state.get("quota_attempts", 0))


@st.cache_data(ttl=86400, max_entries=12, show_spinner=False)
def cached_analysis(bbox, dates):
    # This executes only on a cache miss. Cached comparisons do not use credits.
    validate_selection(bbox, dates)
    load_credentials()
    limits = service_limits()
    if not limits["analysis_lock"].acquire(blocking=False):
        raise SatelliteAPIError("Another comparison is running. Please try again shortly.")
    try:
        if session_remaining() <= 0:
            raise SatelliteAPIError("This session has used its new-comparison allowance. Cached comparisons are still available.")
        if limits["last_analysis"] and time.monotonic()-limits["last_analysis"] < COOLDOWN_SECONDS:
            raise SatelliteAPIError(f"Wait {COOLDOWN_SECONDS} seconds between new comparisons.")
        try:
            reserve()
        except QuotaExceeded as error:
            raise SatelliteAPIError(str(error)) from None
        except (OSError, sqlite3.Error):
            raise SatelliteAPIError("The usage budget is temporarily unavailable. New requests are paused.") from None
        st.session_state.quota_attempts += 1
        limits["last_analysis"] = time.monotonic()
        return run_global_analysis(list(bbox), *dates, width=GRID_SIZE, height=GRID_SIZE)
    finally:
        limits["analysis_lock"].release()


def render_usage():
    if not credentials_ready():
        st.info("Live comparisons are temporarily unavailable. The research archive can be explored without an API connection.")
        st.button("Open published observations", on_click=lambda: setattr(st.session_state, "main_navigation", "Imagery"),
                  width="stretch")
        return False
    try:
        budget = remaining()
    except (OSError, sqlite3.Error):
        st.warning("The public usage budget is temporarily unavailable.")
        return False
    st.caption(f"Public access · {session_remaining()} of {SESSION_LIMIT} new comparisons left in this session. "
               f"{budget} of {DAILY_LIMIT} shared daily comparisons left (UTC). Saved comparisons may be reused for 24 hours.")
    return True


def make_report(result, metadata):
    return {"metadata": metadata, "statistics": result["statistics"], "hotspots": result["hotspots"],
            "method": "NDVI threshold-based candidate detection",
            "candidate_rule": {"baseline_ndvi_min": .65, "recent_ndvi_max": .60,
                               "ndvi_change_max": -.20, "minimum_connected_pixels": 10},
            "independent_confirmation": False, "limitations": LIMITATIONS}


def make_geojson(hotspots):
    features = []
    for item in hotspots:
        props = {k: v for k, v in item.items() if k not in ("latitude", "longitude")}
        props["status"] = "unverified candidate"
        features.append({"type": "Feature",
                         "geometry": {"type": "Point", "coordinates": [item["longitude"], item["latitude"]]},
                         "properties": props})
    return {"type": "FeatureCollection", "features": features}


def render_results(result, metadata):
    stats = result["statistics"]
    st.divider()
    st.header("Regional analysis")
    st.write(metadata["location"])
    st.caption(f"{metadata['baseline_start']} – {metadata['baseline_end']}  ·  "
               f"{metadata['recent_start']} – {metadata['recent_end']}  ·  Sentinel-2 L2A")
    a, b, c, d = st.columns(4)
    a.metric("Study area", f"{stats['total_area_km2']:.2f} km²")
    b.metric("Comparable coverage", f"{stats['comparable_percentage']:.2f}%")
    c.metric("Candidate loss", f"{stats['candidate_loss_ha']:.2f} ha")
    d.metric("Candidate hotspots", stats["hotspot_count"])
    st.caption(f"Output grid: {GRID_SIZE} × {GRID_SIZE}. Equivalent square pixel size: "
               f"approximately {np.sqrt(stats['total_area_km2']*1e6/GRID_SIZE**2):.1f} m. "
               "This is not necessarily the native Sentinel-2 resolution.")
    st.markdown('<div class="editorial-note"><strong>Research notice.</strong> The global explorer uses '
                'NDVI thresholds, not the Brazil U-Net model. Candidate loss requires independent verification.</div>',
                unsafe_allow_html=True)
    if stats["comparable_percentage"] < 70:
        st.warning("Low comparable coverage. Try a different date window before interpreting changes.")

    tabs = st.tabs(["Imagery", "Vegetation index", "Change detection", "Hotspot map", "Downloads"])
    with tabs[0]:
        l, r = st.columns(2)
        l.image(result["before_rgb"], caption="Baseline observation window", width="stretch")
        r.image(result["after_rgb"], caption="Recent observation window", width="stretch")
        st.caption("True-colour reflectance; matching brightness scaling applied to both observations.")
    with tabs[1]:
        l, r = st.columns(2)
        l.metric("Baseline mean NDVI", f"{stats['mean_ndvi_before']:.4f}")
        r.metric("Recent mean NDVI", f"{stats['mean_ndvi_after']:.4f}",
                 delta=f"{stats['mean_ndvi_change']:.4f}")
        fig = Figure(figsize=(11, 5), facecolor="#F6F3EB", layout="constrained")
        axes = fig.subplots(1, 2)
        cmap = colormaps["RdYlGn"].with_extremes(bad="#C9C8BE")
        for ax, key, title in zip(axes, ["ndvi_before", "ndvi_after"], ["Baseline NDVI", "Recent NDVI"]):
            im = ax.imshow(np.where(result["comparable_mask"], result[key], np.nan),
                           cmap=cmap, vmin=-1, vmax=1)
            ax.set_title(title, color="#203B2B")
            ax.axis("off")
        fig.colorbar(im, ax=axes, shrink=.8, label="NDVI")
        st.pyplot(fig)
        st.caption("Higher NDVI generally indicates greener vegetation. Grey pixels are excluded in both observations.")
    with tabs[2]:
        a,b,c=st.columns(3)
        a.metric("Greenness decline", f"{stats['vegetation_loss_ha']:.2f} ha")
        b.metric("Greenness increase", f"{stats['vegetation_gain_ha']:.2f} ha")
        c.metric("Relatively stable", f"{stats['stable_area_ha']:.2f} ha")
        fig = Figure(figsize=(11,5), facecolor="#F6F3EB", layout="constrained")
        axes = fig.subplots(1,2)
        im=axes[0].imshow(result["change"], cmap="BrBG", vmin=-.5, vmax=.5)
        fig.colorbar(im,ax=axes[0],shrink=.8,label="NDVI change")
        axes[0].set_title("Recent − baseline NDVI")
        axes[1].imshow(result["after_rgb"])
        overlay=np.zeros((*result["candidate_mask"].shape,4))
        overlay[result["candidate_mask"]]=[.68,.30,.20,.85]
        axes[1].imshow(overlay)
        axes[1].set_title("Candidate loss overlay")
        for ax in axes: ax.axis("off")
        st.pyplot(fig)
        st.caption("The overlay uses additional vegetation and cluster-size rules; not all greenness decline is classed as candidate loss.")
    with tabs[3]:
        w,s,e,n=metadata["bbox"]
        m=folium.Map(location=[(s+n)/2,(w+e)/2],tiles="OpenStreetMap",control_scale=True)
        bundle_map(m)
        m.fit_bounds([[s,w],[n,e]])
        folium.Rectangle([[s,w],[n,e]],color="#31583D",fill=False).add_to(m)
        for item in result["hotspots"][:500]:
            folium.CircleMarker([item["latitude"],item["longitude"]],radius=5,color="#AD4D37",
                fill=True,fill_opacity=.8,tooltip=f"Candidate {item['hotspot_id']} · {item['area_ha']:.2f} ha",
                popup=f"NDVI change: {item['mean_ndvi_change']:.4f}").add_to(m)
        st_folium(m,height=450,use_container_width=True,returned_objects=[],key="global_results_map")
        st.caption("Markers show the centroids of up to 500 largest candidate clusters; not exact boundaries.")
        if result["hotspots"]:
            st.dataframe(pd.DataFrame(result["hotspots"]).round(5),hide_index=True,width="stretch")
        else:
            st.info("No candidate clusters meet the detection rules.")
    with tabs[4]:
        report=make_report(result,metadata)
        cols=["hotspot_id","latitude","longitude","pixels","area_ha","mean_ndvi_change"]
        st.download_button("Analysis report (JSON)",json.dumps(report,indent=2,allow_nan=False),
                           "forestwatch_analysis.json","application/json")
        st.download_button("Hotspot table (CSV)",pd.DataFrame(result["hotspots"],columns=cols).to_csv(index=False),
                           "forestwatch_hotspots.csv","text/csv")
        st.download_button("Hotspot centroids (GeoJSON)",json.dumps(make_geojson(result["hotspots"]),allow_nan=False),
                           "forestwatch_hotspots.geojson","application/geo+json")
        with st.expander("Method and limitations"):
            for limitation in LIMITATIONS: st.write(f"• {limitation}")


def render():
    initialize_state()
    # A map-first workspace with a compact control panel. On narrow screens the
    # native Streamlit columns stack without clipping widgets.
    left, right = st.columns([1, 2.25], gap="large")
    with left:
        with st.container(border=True, key="explorer_controls"):
            render_location_search()
            st.divider()
            dates = render_dates()
            st.divider()
            st.subheader("Compare observations")
            allowed = render_usage()
            analyse_clicked = st.button("Analyse selected region", type="primary", disabled=not allowed,
                                        width="stretch")
    with right:
        with st.container(key="explorer_map"):
            render_map()
    if analyse_clicked and allowed:
        bbox = [round(v, 6) for v in st.session_state.global_bbox]
        try:
            validate_selection(bbox, dates)
            with st.spinner("Retrieving Sentinel-2 observations and calculating vegetation change…"):
                result = cached_analysis(tuple(bbox), tuple(dates))
            st.session_state.global_result = result
            st.session_state.global_metadata = {
                "location": st.session_state.global_location, "bbox": bbox,
                "baseline_start": str(dates[0]), "baseline_end": str(dates[1]),
                "recent_start": str(dates[2]), "recent_end": str(dates[3]),
                "source": "Copernicus Sentinel-2 L2A", "grid": f"{GRID_SIZE} × {GRID_SIZE}"
            }
            st.rerun()
        except (ValueError, SatelliteAPIError) as exc:
            st.error(str(exc))
        except requests.RequestException:
            st.error("The satellite service could not be reached. Try again later.")
        except Exception:
            logging.getLogger(__name__).exception("Global satellite analysis failed")
            st.error("Satellite analysis could not finish. Try another observation period or try again later.")
    if st.session_state.global_result is not None:
        metadata = st.session_state.global_metadata
        previous_dates = tuple(metadata[k] for k in ("baseline_start","baseline_end","recent_start","recent_end"))
        if metadata["bbox"] != [round(v, 6) for v in st.session_state.global_bbox] or previous_dates != tuple(map(str, dates)):
            st.info("Showing your previous successful comparison. Run again to analyse the current selection.")
        render_results(st.session_state.global_result, metadata)
