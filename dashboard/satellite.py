
"""
ForestWatch-AI - Satellite Imagery Module
"""

from pathlib import Path

import streamlit as st

from backend import get_dashboard_summary

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"


def show_image(filename, caption):

    path = OUTPUTS / filename

    if path.exists():
        st.image(
            str(path),
            caption=caption,
            width="stretch"
        )

        st.download_button(
            label="Download visualization",
            data=path.read_bytes(),
            file_name=filename,
            mime="image/png",
            key=f"download_{filename}"
        )

    else:
        st.warning(f"Image unavailable: {filename}")


def render():

    summary = get_dashboard_summary()

    st.subheader("Satellite Imagery Explorer")

    st.write(
        "Explore historical satellite observations, "
        "vegetation health and spatial changes "
        "across the selected study area."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Satellite", "Sentinel-2")
    c2.metric("Baseline", "2019")
    c3.metric("Recent", "2026")
    c4.metric("Resolution", "~10 m")

    st.divider()

    tabs = st.tabs([
        "True Color",
        "NDVI Analysis",
        "Vegetation Change",
        "Cloud Masking",
        "AI Predictions"
    ])

    # TAB 1 - True color imagery

    with tabs[0]:

        st.markdown("### Historical Satellite Comparison")

        st.caption(
            "29 August 2019 vs 28 September 2026"
        )

        show_image(
            "day1_satellite_comparison.png",
            "True-color Sentinel-2 satellite observations"
        )

        st.markdown("#### About the imagery")

        st.write(
            "True-color imagery combines the red, "
            "green and blue spectral bands to represent "
            "the Earth's surface approximately as it "
            "appears to the human eye."
        )

        st.info(
            "Changes in visible color can result from "
            "vegetation removal, agricultural activity, "
            "seasonal variation or atmospheric conditions."
        )

    # TAB 2 - NDVI

    with tabs[1]:

        st.markdown("### Vegetation Health Analysis")

        st.write(
            "The Normalized Difference Vegetation Index "
            "(NDVI) estimates vegetation greenness "
            "using near-infrared and red reflectance."
        )

        st.latex(
            r"NDVI = \frac{NIR - Red}{NIR + Red}"
        )

        st.caption(
            "Sentinel-2 bands: B08 (NIR) and B04 (Red)"
        )

        show_image(
            "ndvi_comparison.png",
            "Spatial distribution of NDVI in 2019 and 2026"
        )

        st.markdown("#### Interpreting NDVI")

        st.table({
            "Approximate NDVI range": [
                "-1.0 to 0.0",
                "0.0 to 0.2",
                "0.2 to 0.5",
                "0.5 to 1.0"
            ],
            "Typical interpretation": [
                "Water or other non-vegetated surfaces",
                "Bare or sparsely vegetated surfaces",
                "Moderate vegetation",
                "Dense or vigorous vegetation"
            ]
        })

        st.caption(
            "These ranges are illustrative, not universal "
            "land-cover classification thresholds."
        )

    # TAB 3 - Vegetation change

    with tabs[2]:

        st.markdown("### Vegetation Change Detection")

        st.latex(
            r"\Delta NDVI = NDVI_{2026} - NDVI_{2019}"
        )

        show_image(
            "ndvi_change_map.png",
            "NDVI change distribution and histogram"
        )

        st.divider()

        show_image(
            "change_classes_map.png",
            "Threshold-based vegetation change classes"
        )

        st.markdown("#### Change classification")

        st.table({
            "Class": [
                "Severe vegetation loss",
                "Moderate vegetation loss",
                "Stable",
                "Moderate vegetation gain",
                "Strong vegetation gain"
            ],
            "NDVI change threshold": [
                "≤ -0.25",
                "-0.25 < change ≤ -0.10",
                "-0.10 < change < +0.10",
                "+0.10 ≤ change < +0.25",
                "≥ +0.25"
            ]
        })

        st.warning(
            "Vegetation loss is not automatically "
            "equivalent to deforestation. Agricultural "
            "harvesting and seasonal changes may produce "
            "similar NDVI reductions."
        )

    # TAB 4 - Cloud masking

    with tabs[3]:

        st.markdown("### Cloud and Invalid Pixel Masking")

        st.write(
            "Sentinel-2 Scene Classification data "
            "was used to retain vegetation and "
            "non-vegetated land pixels while excluding "
            "clouds, shadows and other unsuitable classes."
        )

        total = summary["total_area_km2"]
        valid = summary["valid_area_km2"]

        coverage = 100 * valid / total if total else 0

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total Area",
            f"{total:.2f} km²"
        )

        c2.metric(
            "Comparable Area",
            f"{valid:.2f} km²"
        )

        c3.metric(
            "Valid Coverage",
            f"{coverage:.2f}%"
        )

        show_image(
            "preprocess_mask_comparison.png",
            "Preprocessing and common valid pixel mask"
        )

        st.caption(
            "Only comparable valid pixels are included "
            "in the subsequent change analysis."
        )

    # TAB 5 - AI predictions

    with tabs[4]:

        st.markdown("### Deep Learning Predictions")

        c1, c2, c3 = st.columns(3)

        c1.metric("Architecture", "U-Net")

        c2.metric(
            "AI Candidate Area",
            f"{summary['ai_candidate_area_ha']:,.2f} ha"
        )

        c3.metric(
            "Decision Threshold",
            f"{summary['threshold']:.2f}"
        )

        show_image(
            "ai_full_image_prediction.png",
            "Full-image U-Net candidate predictions"
        )

        st.divider()

        show_image(
            "ai_ndvi_comparison.png",
            "Comparison between AI and NDVI detections"
        )

        st.warning(
            "The model was trained using NDVI-derived "
            "weak labels. AI-only predictions require "
            "additional independent investigation."
        )
