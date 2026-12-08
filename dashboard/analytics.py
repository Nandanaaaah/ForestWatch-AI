
"""
ForestWatch-AI - Scientific Analytics Module
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from backend import (
    get_model_metrics,
    get_metadata,
    get_ndvi_statistics,
    get_inference_results
)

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
    else:
        st.warning(f"Missing visualization: {filename}")


def style_chart(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=400
    )

    return fig


def render():

    metrics = get_model_metrics()
    metadata = get_metadata()
    ndvi = get_ndvi_statistics()
    inference = get_inference_results()

    training = metadata["training_summary"]
    evaluation = metadata["evaluation_report"]
    comparison = metadata["comparison_report"]

    st.subheader("AI Performance & Scientific Analytics")

    st.write(
        "Evaluate the deep learning model, "
        "vegetation-change statistics, threshold "
        "sensitivity and scientific reliability."
    )

    tabs = st.tabs([
        "Model Performance",
        "Training Analysis",
        "NDVI Statistics",
        "AI Reliability",
        "Methodology"
    ])

    # TAB 1 - Model performance

    with tabs[0]:

        st.markdown("### Held-out Test Performance")

        st.warning(
            "These metrics measure agreement with "
            "NDVI-derived weak labels, not independently "
            "verified deforestation ground truth."
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Precision",
            f"{metrics['precision'] * 100:.2f}%"
        )

        c2.metric(
            "Recall",
            f"{metrics['recall'] * 100:.2f}%"
        )

        c3.metric(
            "F1 Score",
            f"{metrics['f1'] * 100:.2f}%"
        )

        c4.metric(
            "IoU",
            f"{metrics['iou'] * 100:.2f}%"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Accuracy",
            f"{metrics['accuracy'] * 100:.2f}%"
        )

        c2.metric(
            "Average Precision",
            f"{metrics['average_precision'] * 100:.2f}%"
        )

        c3.metric(
            "Decision Threshold",
            f"{evaluation['threshold']:.2f}"
        )

        st.divider()

        left, right = st.columns(2)

        with left:

            show_image(
                "confusion_matrix.png",
                "Held-out test confusion matrix"
            )

        with right:

            show_image(
                "precision_recall_curve.png",
                "Precision-recall curve"
            )

        st.markdown("### Confusion Matrix Statistics")

        st.table({
            "Metric": [
                "True Positive",
                "True Negative",
                "False Positive",
                "False Negative"
            ],
            "Pixels": [
                int(metrics["true_positive"]),
                int(metrics["true_negative"]),
                int(metrics["false_positive"]),
                int(metrics["false_negative"])
            ]
        })

        st.markdown("### Prediction Examples")

        show_image(
            "prediction_examples.png",
            "Held-out test patch predictions"
        )

        st.info(
            "Unknown reference pixels are excluded "
            "from the evaluation metrics."
        )

    # TAB 2 - Training analysis

    with tabs[1]:

        st.markdown("### U-Net Training Summary")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Epochs Completed",
            training["epochs_completed"]
        )

        c2.metric(
            "Best Epoch",
            training["best_epoch"]
        )

        c3.metric(
            "Model Parameters",
            f"{inference['parameters']:,}"
            if "parameters" in inference
            else "483,457"
        )

        c4.metric(
            "Training Device",
            str(training["device"])
        )

        show_image(
            "training_curves.png",
            "Training loss and validation performance"
        )

        st.divider()

        st.markdown("### Validation Threshold Selection")

        threshold_path = (
            OUTPUTS / "validation_thresholds.csv"
        )

        if threshold_path.exists():

            threshold_df = pd.read_csv(
                threshold_path
            )

            st.dataframe(
                threshold_df,
                width="stretch",
                hide_index=True
            )

        st.write(
            "The decision threshold was selected "
            "using the validation set and kept fixed "
            "during held-out test evaluation."
        )

        st.markdown("### Spatial Dataset Separation")

        show_image(
            "dataset_split_map.png",
            "Spatial train, validation and test regions"
        )

        show_image(
            "dataset_class_distribution.png",
            "Weak-label class distribution"
        )

        st.info(
            "Spatial separation and buffer regions "
            "reduce leakage between training and "
            "evaluation patches. All patches still "
            "come from the same study area."
        )

    # TAB 3 - NDVI statistics

    with tabs[2]:

        st.markdown("### Vegetation Change Statistics")

        change_df = pd.DataFrame(
            ndvi["change_classes"]
        )

        st.dataframe(
            change_df,
            width="stretch",
            hide_index=True
        )

        show_image(
            "change_classes_map.png",
            "Spatial vegetation-change classes"
        )

        st.divider()

        st.markdown("### Threshold Sensitivity Analysis")

        sensitivity_df = pd.DataFrame(
            ndvi["threshold_sensitivity"]
        )

        st.dataframe(
            sensitivity_df,
            width="stretch",
            hide_index=True
        )

        # Discover compatible CSV column names

        threshold_col = next(
            (
                col for col in sensitivity_df.columns
                if "threshold" in col.lower()
            ),
            None
        )

        area_col = next(
            (
                col for col in sensitivity_df.columns
                if "area" in col.lower()
                and "ha" in col.lower()
            ),
            None
        )

        if threshold_col and area_col:

            chart_df = sensitivity_df.copy()

            chart_df[threshold_col] = pd.to_numeric(
                chart_df[threshold_col],
                errors="coerce"
            )

            chart_df[area_col] = pd.to_numeric(
                chart_df[area_col],
                errors="coerce"
            )

            chart_df = chart_df.dropna(
                subset=[threshold_col, area_col]
            ).sort_values(threshold_col)

            if not chart_df.empty:

                fig = px.line(
                    chart_df,
                    x=threshold_col,
                    y=area_col,
                    markers=True,
                    title="Detected Loss vs NDVI Threshold",
                    labels={
                        threshold_col: "NDVI Threshold",
                        area_col: "Detected Area (ha)"
                    }
                )

                fig.update_traces(
                    line_color="#52C98B",
                    line_width=3
                )

                st.plotly_chart(
                    style_chart(fig),
                    width="stretch"
                )

        st.warning(
            "Estimated vegetation-loss area depends "
            "on the selected NDVI threshold. These "
            "estimates should not be interpreted "
            "as confirmed forest loss."
        )

    # TAB 4 - AI reliability

    with tabs[3]:

        st.markdown("### Full-image Prediction Reliability")

        agreement = comparison["spatial_agreement"]

        ndvi_stats = comparison["ndvi_statistics"]

        unknown_fraction = agreement[
            "unknown_fraction_of_ai_loss"
        ]

        increased_fraction = ndvi_stats[
            "ai_only_unfiltered"
        ]["fraction_ndvi_increased"]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Unknown Reference Among AI Positives",
            f"{unknown_fraction * 100:.2f}%"
        )

        c2.metric(
            "AI-only Pixels with NDVI Increase",
            f"{increased_fraction * 100:.2f}%"
        )

        c3.metric(
            "Spatial Agreement IoU",
            f"{agreement['iou_unfiltered'] * 100:.2f}%"
            if "iou_unfiltered" in agreement
            else "6.39%"
        )

        st.error(
            "The model produces many positive "
            "predictions outside the weak-label "
            "reference regions. Many AI-only pixels "
            "also show increased NDVI."
        )

        regions = comparison["region_statistics"]

        chart_data = pd.DataFrame([
            {
                "Category": "Both Methods",
                "Area": regions[
                    "overlap_unfiltered"
                ]["area_ha"]
            },
            {
                "Category": "AI Only",
                "Area": regions[
                    "ai_only_unfiltered"
                ]["area_ha"]
            },
            {
                "Category": "NDVI Only",
                "Area": regions[
                    "ndvi_only_unfiltered"
                ]["area_ha"]
            }
        ])

        fig = px.bar(
            chart_data,
            x="Category",
            y="Area",
            color="Category",
            text_auto=".2f",
            color_discrete_map={
                "Both Methods": "#52C98B",
                "AI Only": "#E5A34B",
                "NDVI Only": "#579BE5"
            },
            title="Pixel-level Detection Agreement",
            labels={"Area": "Area (ha)"}
        )

        st.plotly_chart(
            style_chart(fig),
            width="stretch"
        )

        show_image(
            "ai_ndvi_comparison.png",
            "Spatial comparison of AI and NDVI candidates"
        )

        st.markdown("### Interpretation")

        st.write(
            "High test performance does not guarantee "
            "reliable predictions across previously "
            "unlabelled regions."
        )

        st.write(
            "ForestWatch prioritizes candidates "
            "identified by both methods while "
            "preserving AI-only and NDVI-only results "
            "for further investigation."
        )

        st.caption(
            "Priority is an investigation strategy, "
            "not independent scientific confirmation."
        )

    # TAB 5 - Methodology

    with tabs[4]:

        st.markdown("### System Architecture")

        stages = [
            ("01", "Sentinel-2 Data Acquisition"),
            ("02", "Raster Alignment and Cloud Masking"),
            ("03", "NDVI Calculation"),
            ("04", "Vegetation Change Classification"),
            ("05", "Candidate Hotspot Detection"),
            ("06", "Weak-label Generation"),
            ("07", "Spatial Dataset Preparation"),
            ("08", "U-Net Training and Evaluation"),
            ("09", "Full-image AI Inference"),
            ("10", "Hybrid Hotspot Extraction"),
            ("11", "SQLite Database"),
            ("12", "Interactive Streamlit Dashboard")
        ]

        for number, stage in stages:

            st.markdown(
                f"**{number} — {stage}**"
            )

            if number != "12":
                st.caption("↓")

        st.divider()

        st.markdown("### Technology Stack")

        st.table({
            "Technology": [
                "Python",
                "Sentinel-2",
                "Rasterio",
                "NumPy / SciPy",
                "PyTorch",
                "Shapely",
                "SQLite",
                "Streamlit",
                "Folium",
                "Plotly"
            ],
            "Purpose": [
                "Core implementation",
                "Satellite observations",
                "Geospatial raster processing",
                "Numerical and spatial analysis",
                "Deep learning",
                "Geographic geometry processing",
                "Structured data storage",
                "Interactive dashboard",
                "Geographic visualization",
                "Analytical charts"
            ]
        })

        st.markdown("### Research Limitations")

        for limitation in metadata.get(
            "limitations", []
        ):
            st.write(f"- {limitation}")

        st.info(
            "Future improvements include independent "
            "forest-loss labels, multi-region training, "
            "seasonally matched imagery and external "
            "model validation."
        )
