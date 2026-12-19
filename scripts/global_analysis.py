
"""
ForestWatch-AI - Global Vegetation Analysis Engine
Automatic satellite-based vegetation change detection.
"""

from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage
from pyproj import Geod

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fetch_satellite import (
    fetch_satellite,
    valid_pixels,
    create_rgb
)

from satellite_api import get_access_token


ROOT = Path(__file__).resolve().parent.parent


def calculate_ndvi(data):

    red = data[2]
    nir = data[3]

    denominator = nir + red

    ndvi = np.full(
        red.shape,
        np.nan,
        dtype=np.float32
    )

    valid = (
        valid_pixels(data)
        & np.isfinite(denominator)
        & (denominator > 0)
    )

    np.divide(
        nir - red,
        denominator,
        out=ndvi,
        where=valid
    )

    # Out-of-range values are not physical NDVI; exclude instead of clipping.
    ndvi[(ndvi < -1) | (ndvi > 1)] = np.nan
    return ndvi


def calculate_pixel_areas(profile):

    transform = profile["transform"]
    height = profile["height"]
    width = profile["width"]

    if profile["crs"].to_epsg() != 4326:
        raise ValueError("Expected EPSG:4326.")

    if transform.b != 0 or transform.d != 0:
        raise ValueError("Rotated grids are unsupported.")

    geod = Geod(ellps="WGS84")

    areas = np.zeros(
        (height, width),
        dtype=np.float64
    )

    for row in range(height):

        west, north = transform @ (0, row)
        east, south = transform @ (1, row + 1)

        area, _ = geod.polygon_area_perimeter(
            [west, east, east, west],
            [north, north, south, south]
        )

        areas[row, :] = abs(area)

    return areas


def analyze_change(
    before,
    after,
    before_profile,
    after_profile
):

    for key in ["crs", "transform", "width", "height"]:

        if before_profile[key] != after_profile[key]:
            raise ValueError(
                f"Satellite grid mismatch: {key}"
            )

    ndvi_before = calculate_ndvi(before)
    ndvi_after = calculate_ndvi(after)

    comparable = (
        np.isfinite(ndvi_before)
        & np.isfinite(ndvi_after)
    )

    if not comparable.any():
        raise ValueError(
            "No comparable clear land pixels."
        )

    change = np.where(
        comparable,
        ndvi_after - ndvi_before,
        np.nan
    )

    areas = calculate_pixel_areas(before_profile)

    loss = comparable & (change <= -0.10)
    gain = comparable & (change >= 0.10)

    stable = comparable & ~loss & ~gain

    candidates = (
        comparable
        & (ndvi_before >= 0.65)
        & (ndvi_after <= 0.60)
        & (change <= -0.20)
        & (before[4] == 4)
    )

    labels, count = ndimage.label(
        candidates,
        structure=np.ones((3, 3))
    )

    sizes = np.bincount(labels.ravel())

    keep = sizes >= 10
    keep[0] = False

    filtered = keep[labels]

    hotspot_labels, hotspot_count = ndimage.label(
        filtered,
        structure=np.ones((3, 3))
    )

    hotspots = []

    transform = before_profile["transform"]

    for hotspot_id, region in enumerate(
        ndimage.find_objects(hotspot_labels),
        start=1
    ):

        if region is None:
            continue

        local_mask = (
            hotspot_labels[region] == hotspot_id
        )

        rows, cols = np.where(local_mask)

        row = rows.mean() + region[0].start
        col = cols.mean() + region[1].start

        lon, lat = transform @ (
            col + 0.5,
            row + 0.5
        )

        hotspots.append({
            "hotspot_id": hotspot_id,
            "latitude": float(lat),
            "longitude": float(lon),
            "pixels": int(local_mask.sum()),
            "area_ha": float(
                areas[region][local_mask].sum() / 10000
            ),
            "mean_ndvi_change": float(
                change[region][local_mask].mean()
            )
        })

    hotspots.sort(
        key=lambda item: item["area_ha"],
        reverse=True
    )

    statistics = {
        "total_area_km2": float(
            areas.sum() / 1e6
        ),
        "comparable_area_km2": float(
            areas[comparable].sum() / 1e6
        ),
        "comparable_percentage": float(
            100 * areas[comparable].sum() / areas.sum()
        ),
        "mean_ndvi_before": float(
            ndvi_before[comparable].mean()
        ),
        "mean_ndvi_after": float(
            ndvi_after[comparable].mean()
        ),
        "mean_ndvi_change": float(
            change[comparable].mean()
        ),
        "vegetation_loss_ha": float(
            areas[loss].sum() / 10000
        ),
        "vegetation_gain_ha": float(
            areas[gain].sum() / 10000
        ),
        "stable_area_ha": float(
            areas[stable].sum() / 10000
        ),
        "candidate_loss_ha": float(
            areas[filtered].sum() / 10000
        ),
        "hotspot_count": int(hotspot_count),
        "independently_confirmed": False
    }

    return {
        "statistics": statistics,
        "hotspots": hotspots,
        "ndvi_before": ndvi_before,
        "ndvi_after": ndvi_after,
        "change": change,
        "candidate_mask": filtered,
        "comparable_mask": comparable,
        "before_rgb": create_rgb(before),
        "after_rgb": create_rgb(after)
    }


def run_global_analysis(
    bbox,
    baseline_start,
    baseline_end,
    recent_start,
    recent_end,
    width=512,
    height=512
):

    token = get_access_token()

    before, before_profile = fetch_satellite(
        bbox,
        baseline_start,
        baseline_end,
        width,
        height,
        token
    )

    after, after_profile = fetch_satellite(
        bbox,
        recent_start,
        recent_end,
        width,
        height,
        token
    )

    return analyze_change(
        before,
        after,
        before_profile,
        after_profile
    )


def save_visualization(result, output_path):

    fig, axes = plt.subplots(
        2, 3,
        figsize=(16, 10)
    )

    axes[0, 0].imshow(result["before_rgb"])
    axes[0, 0].set_title("Baseline satellite imagery")

    axes[0, 1].imshow(result["after_rgb"])
    axes[0, 1].set_title("Recent satellite imagery")

    change_plot = axes[0, 2].imshow(
        result["change"],
        cmap="RdYlGn",
        vmin=-0.5,
        vmax=0.5
    )

    axes[0, 2].set_title("NDVI change")

    fig.colorbar(
        change_plot,
        ax=axes[0, 2],
        fraction=0.046
    )

    axes[1, 0].imshow(
        result["ndvi_before"],
        cmap="RdYlGn",
        vmin=0,
        vmax=1
    )

    axes[1, 0].set_title("Baseline NDVI")

    axes[1, 1].imshow(
        result["ndvi_after"],
        cmap="RdYlGn",
        vmin=0,
        vmax=1
    )

    axes[1, 1].set_title("Recent NDVI")

    axes[1, 2].imshow(result["after_rgb"])

    overlay = np.zeros(
        (*result["candidate_mask"].shape, 4)
    )

    overlay[result["candidate_mask"]] = [
        1, 0.15, 0.1, 0.8
    ]

    axes[1, 2].imshow(overlay)
    axes[1, 2].set_title("Candidate vegetation loss")

    for ax in axes.ravel():
        ax.axis("off")

    fig.suptitle(
        "ForestWatch-AI | Global Vegetation Analysis",
        fontsize=20
    )

    plt.tight_layout()

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


def test_analysis():

    import json

    print("=" * 60)
    print("GLOBAL VEGETATION ANALYSIS TEST")
    print("=" * 60)

    bbox = [77.00, 10.04, 77.05, 10.09]

    print("Location: Munnar region, Kerala")
    print("Baseline: January 2019")
    print("Recent: January 2026")

    print("Requesting baseline satellite imagery...")

    before, before_profile = fetch_satellite(
        bbox,
        "2019-01-01",
        "2019-01-31"
    )

    print("[PASS] Baseline imagery received")

    # Reuse the January 2026 image already downloaded.
    recent_path = (
        ROOT / "data" / "global_cache" / "munnar_test.tif"
    )

    with rasterio.open(recent_path) as dataset:
        after = dataset.read()
        after_profile = dataset.profile.copy()

    print("[PASS] Recent imagery loaded from cache")

    result = analyze_change(
        before,
        after,
        before_profile,
        after_profile
    )

    print("[PASS] NDVI calculated")
    print("[PASS] Geographic pixel areas calculated")
    print("[PASS] Vegetation change classified")
    print("[PASS] Hotspots extracted")

    print("\nANALYSIS STATISTICS")

    for key, value in result["statistics"].items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    output_dir = ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "location": "Munnar region, Kerala, India",
        "bbox": bbox,
        "baseline_window": [
            "2019-01-01", "2019-01-31"
        ],
        "recent_window": [
            "2026-01-01", "2026-01-31"
        ],
        "statistics": result["statistics"],
        "hotspots": result["hotspots"]
    }

    report_path = output_dir / "global_analysis_test.json"

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    figure_path = output_dir / "global_analysis_test.png"

    save_visualization(result, figure_path)

    print("\n[PASS] JSON report saved")
    print("[PASS] Analysis visualization saved")

    print("=" * 60)
    print("RESULT: GLOBAL ANALYSIS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    test_analysis()

