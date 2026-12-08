
"""
ForestWatch-AI - Reports and Downloads
"""

import io
import json
import zipfile
from pathlib import Path

import streamlit as st

from backend import (
    get_dashboard_summary,
    get_limitations
)

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"


REPORT_GROUPS = {
    "Vegetation Change Reports": [
        (
            "change_class_statistics.csv",
            "Vegetation change classification statistics"
        ),
        (
            "threshold_sensitivity.csv",
            "NDVI threshold sensitivity analysis"
        ),
        (
            "ndvi_report.txt",
            "NDVI analysis report"
        ),
        (
            "label_statistics.csv",
            "Weak-label distribution"
        )
    ],

    "Geographic Hotspot Data": [
        (
            "hotspot_statistics.csv",
            "NDVI hotspot statistics"
        ),
        (
            "hotspots.geojson",
            "NDVI hotspot polygons"
        ),
        (
            "hybrid_hotspot_statistics.csv",
            "Hybrid hotspot statistics"
        ),
        (
            "hybrid_hotspots.geojson",
            "Hybrid hotspot polygons"
        ),
        (
            "hybrid_hotspot_centroids.geojson",
            "Hybrid hotspot coordinates"
        ),
        (
            "hybrid_hotspot_summary.json",
            "Hybrid hotspot analysis summary"
        )
    ],

    "AI Model Evaluation": [
        (
            "evaluation_metrics.json",
            "Held-out weak-label evaluation metrics"
        ),
        (
            "training_summary.json",
            "U-Net training summary"
        ),
        (
            "training_history.csv",
            "Epoch-wise training history"
        ),
        (
            "validation_thresholds.csv",
            "Validation threshold analysis"
        ),
        (
            "ai_inference_summary.json",
            "Full-image inference summary"
        ),
        (
            "ai_comparison_summary.json",
            "AI and NDVI comparison report"
        ),
        (
            "ai_comparison_statistics.csv",
            "AI and NDVI comparison statistics"
        ),
        (
            "dataset_verification_report.txt",
            "Spatial dataset verification report"
        )
    ],

    "Visualizations": [
        (
            "day1_satellite_comparison.png",
            "Historical satellite imagery"
        ),
        (
            "ndvi_comparison.png",
            "NDVI comparison"
        ),
        (
            "ndvi_change_map.png",
            "NDVI change map"
        ),
        (
            "change_classes_map.png",
            "Vegetation change classes"
        ),
        (
            "ai_full_image_prediction.png",
            "U-Net prediction map"
        ),
        (
            "ai_ndvi_comparison.png",
            "AI and NDVI spatial comparison"
        ),
        (
            "hybrid_hotspots_map.png",
            "Hybrid hotspot map"
        ),
        (
            "training_curves.png",
            "Model training curves"
        ),
        (
            "confusion_matrix.png",
            "Confusion matrix"
        ),
        (
            "precision_recall_curve.png",
            "Precision-recall curve"
        ),
        (
            "prediction_examples.png",
            "Model prediction examples"
        )
    ]
}


MIME_TYPES = {
    ".csv": "text/csv",
    ".json": "application/json",
    ".geojson": "application/geo+json",
    ".png": "image/png",
    ".txt": "text/plain"
}


def format_size(size):

    if size >= 1024 * 1024:
        return f"{size / (1024 * 1024):.2f} MB"

    return f"{size / 1024:.2f} KB"


def generate_summary():

    summary = get_dashboard_summary()

    lines = [
        "FORESTWATCH-AI",
        "SATELLITE VEGETATION MONITORING REPORT",
        "=" * 50,
        "",
        f"Study region: {summary['study_region']}",
        f"Baseline date: {summary['baseline_date']}",
        f"Recent date: {summary['recent_date']}",
        "",
        "STUDY AREA",
        f"Total area: {summary['total_area_km2']:.2f} km2",
        f"Comparable area: {summary['valid_area_km2']:.2f} km2",
        "",
        "HOTSPOT ANALYSIS",
        f"Total candidate hotspots: {summary['total_hotspots']}",
        f"Priority candidates: {summary['priority_hotspots']}",
        f"Priority area: {summary['priority_area_ha']:.2f} ha",
        f"AI candidate area: {summary['ai_candidate_area_ha']:.2f} ha",
        "",
        "MODEL EVALUATION",
        "Reference: NDVI-derived weak labels",
        f"Precision: {summary['test_precision'] * 100:.2f}%",
        f"Recall: {summary['test_recall'] * 100:.2f}%",
        f"F1 score: {summary['test_f1'] * 100:.2f}%",
        f"IoU: {summary['test_iou'] * 100:.2f}%",
        f"Accuracy: {summary['test_accuracy'] * 100:.2f}%",
        f"Decision threshold: {summary['threshold']:.2f}",
        "",
        "SCIENTIFIC LIMITATIONS"
    ]

    for limitation in get_limitations():
        lines.append(f"- {limitation}")

    lines.extend([
        "",
        "IMPORTANT NOTICE",
        "All detected hotspots are unverified candidates.",
        "Independent deforestation validation is pending.",
        "Agreement between AI and NDVI is not independent",
        "confirmation because the model uses NDVI-derived",
        "weak labels."
    ])

    return "\n".join(lines)


def build_archive():

    buffer = io.BytesIO()

    with zipfile.ZipFile(
        buffer,
        mode="w",
        compression=zipfile.ZIP_DEFLATED
    ) as archive:

        archive.writestr(
            "ForestWatch_Project_Summary.txt",
            generate_summary()
        )

        for group, reports in REPORT_GROUPS.items():

            folder = group.replace(" ", "_")

            for filename, description in reports:

                path = OUTPUTS / filename

                if path.is_file():

                    archive.write(
                        path,
                        arcname=f"{folder}/{filename}"
                    )

    buffer.seek(0)

    return buffer.getvalue()


def render():

    st.subheader("Reports & Downloads")

    st.write(
        "Access the scientific reports, geographic "
        "datasets, model evaluation results and "
        "visualizations generated by ForestWatch-AI."
    )

    available = [
        OUTPUTS / filename
        for reports in REPORT_GROUPS.values()
        for filename, description in reports
        if (OUTPUTS / filename).is_file()
    ]

    total_size = sum(
        path.stat().st_size
        for path in available
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Available Files",
        len(available)
    )

    c2.metric(
        "Report Categories",
        len(REPORT_GROUPS)
    )

    c3.metric(
        "Total Download Size",
        format_size(total_size)
    )

    st.divider()

    st.markdown("### Complete Research Package")

    st.write(
        "Download all available reports, geographic "
        "data and visualizations in one ZIP archive."
    )

    left, right = st.columns(2)

    with left:

        st.download_button(
            "Download Complete ZIP Package",
            data=build_archive(),
            file_name="ForestWatch_Research_Package.zip",
            mime="application/zip",
            type="primary"
        )

    with right:

        st.download_button(
            "Download Project Summary",
            data=generate_summary().encode("utf-8"),
            file_name="ForestWatch_Project_Summary.txt",
            mime="text/plain"
        )

    st.divider()

    st.markdown("### Individual Reports")

    for group, reports in REPORT_GROUPS.items():

        with st.expander(group):

            for filename, description in reports:

                path = OUTPUTS / filename

                if not path.is_file():

                    st.caption(
                        f"Unavailable: {filename}"
                    )

                    continue

                left, right = st.columns([3, 1])

                with left:

                    st.markdown(
                        f"**{description}**"
                    )

                    st.caption(
                        f"{filename} | "
                        f"{format_size(path.stat().st_size)}"
                    )

                with right:

                    st.download_button(
                        "Download",
                        data=path.read_bytes(),
                        file_name=filename,
                        mime=MIME_TYPES.get(
                            path.suffix.lower(),
                            "application/octet-stream"
                        ),
                        key=f"report_{filename}"
                    )

                st.divider()

    st.warning(
        "All reports describe experimental vegetation "
        "change candidates. They must not be presented "
        "as independently verified deforestation data."
    )

    st.caption(
        "Source imagery: Copernicus Sentinel-2 L2A."
    )
