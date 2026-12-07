
"""
ForestWatch-AI - Day 5
AI and hybrid hotspot extraction.

Categories:
    1: Both AI and NDVI
    2: AI only
    3: NDVI only

All detections remain unverified candidates.
"""

import csv
import json
import argparse

import numpy as np
import rasterio

from scipy import ndimage
from rasterio.features import shapes
from rasterio.warp import transform as warp_transform

from shapely.geometry import shape, mapping, MultiPolygon
from shapely.ops import unary_union, transform
from shapely import make_valid

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from common import (
    PROC_DIR,
    OUT_DIR,
    grid_of,
    compare_grids,
    read_band,
    finite_valid,
    save_geotiff,
    fatal,
)


FILES = {
    "ai": PROC_DIR / "ai_loss_prediction.tif",
    "score": PROC_DIR / "ai_loss_probability.tif",
    "valid": PROC_DIR / "ai_inference_valid_mask.tif",
    "ndvi": PROC_DIR / "hotspot_candidates_unfiltered.tif",
    "baseline": PROC_DIR / "ndvi_2019.tif",
    "recent": PROC_DIR / "ndvi_2026.tif",
    "change": PROC_DIR / "ndvi_change.tif",
    "labels": PROC_DIR / "candidate_labels.tif",
}

CATEGORIES = {
    1: "both_methods",
    2: "ai_only",
    3: "ndvi_only",
}

COLORS = {
    1: "#c62828",
    2: "#f28e2b",
    3: "#4285d4",
}


def load_inputs():

    for path in FILES.values():
        if not path.exists():
            fatal(f"Missing file: {path}")

    reference = grid_of(FILES["ai"])

    arrays = {}
    masks = {}

    for key, path in FILES.items():

        problems = compare_grids(
            reference, grid_of(path)
        )

        if problems:
            fatal(f"Grid mismatch: {key}: {problems}")

        arr, mask, info = read_band(path)

        arrays[key] = arr

        masks[key] = finite_valid(
            arr, mask, info["nodata"]
        )

        print("Grid verified:", path.name)

    return arrays, masks, reference


def polygon_parts(geometry):

    if geometry.is_empty:
        return []

    if geometry.geom_type == "Polygon":
        return [geometry]

    if geometry.geom_type in (
        "MultiPolygon", "GeometryCollection"
    ):

        result = []

        for part in geometry.geoms:
            result.extend(polygon_parts(part))

        return result

    return []


def extract_clusters(
    candidate_mask,
    category,
    minimum_pixels,
    start_id,
    output_ids
):

    labels, total = ndimage.label(
        candidate_mask,
        structure=np.ones((3, 3), dtype=np.uint8)
    )

    sizes = np.bincount(labels.ravel())

    keep = np.flatnonzero(
        sizes >= minimum_pixels
    )

    keep = keep[keep != 0]

    keep = sorted(
        keep,
        key=lambda x: (-int(sizes[x]), int(x))
    )

    lookup = np.zeros(
        total + 1,
        dtype=np.int32
    )

    records = []

    for index, old_id in enumerate(keep):

        new_id = start_id + index

        lookup[old_id] = new_id

        records.append({
            "hotspot_id": int(new_id),
            "category": CATEGORIES[category],
            "category_code": category,
            "pixels": int(sizes[old_id]),
        })

    mapped = lookup[labels]

    retained = mapped > 0

    output_ids[retained] = mapped[retained]

    statistics = {
        "raw_clusters": int(total),
        "retained_clusters": len(records),
        "removed_clusters": int(total - len(records)),
        "raw_pixels": int(candidate_mask.sum()),
        "retained_pixels": int(retained.sum()),
        "removed_pixels": int(
            candidate_mask.sum() - retained.sum()
        ),
    }

    return retained, records, statistics


def build_geometries(ids, reference):

    geometries = {}

    for geom, value in shapes(
        ids,
        mask=ids > 0,
        transform=reference["transform"],
        connectivity=4
    ):

        hotspot_id = int(value)

        geometries.setdefault(
            hotspot_id, []
        ).append(shape(geom))

    def to_wgs84(x, y, z=None):

        lon, lat = warp_transform(
            reference["crs"],
            "EPSG:4326",
            list(np.atleast_1d(x)),
            list(np.atleast_1d(y))
        )

        return lon, lat

    output = {}

    for hotspot_id, parts in geometries.items():

        geom = make_valid(
            unary_union(parts)
        )

        polygons = polygon_parts(geom)

        if not polygons:
            fatal(
                f"No polygon for hotspot {hotspot_id}"
            )

        geom = make_valid(
            unary_union(polygons)
        )

        polygons = polygon_parts(geom)

        geom = (
            polygons[0]
            if len(polygons) == 1
            else MultiPolygon(polygons)
        )

        if geom.is_empty or not geom.is_valid:
            fatal(
                f"Invalid projected geometry: {hotspot_id}"
            )

        geographic = make_valid(
            transform(to_wgs84, geom)
        )

        parts = polygon_parts(geographic)

        if not parts:
            fatal(
                f"Empty geographic geometry: {hotspot_id}"
            )

        geographic = (
            parts[0]
            if len(parts) == 1
            else MultiPolygon(parts)
        )

        if geographic.is_empty or not geographic.is_valid:
            fatal(
                f"Invalid geographic geometry: {hotspot_id}"
            )

        output[hotspot_id] = (
            geom,
            geographic
        )

    return output


def create_records(
    records,
    ids,
    arrays,
    reference,
    pixel_area
):

    geometries = build_geometries(
        ids, reference
    )

    features = []
    centroids = []

    flat_ids = ids.ravel()

    maximum_id = int(ids.max())

    counts = np.bincount(
        flat_ids,
        minlength=maximum_id + 1
    )

    sums = {}

    for key in [
        "baseline", "recent", "change", "score"
    ]:

        sums[key] = np.bincount(
            flat_ids,
            weights=arrays[key].ravel(),
            minlength=maximum_id + 1
        )

    unknown_counts = np.bincount(
        flat_ids,
        weights=(
            arrays["labels"].ravel() == 255
        ).astype(np.float64),
        minlength=maximum_id + 1
    )

    increased_counts = np.bincount(
        flat_ids,
        weights=(
            arrays["change"].ravel() > 0
        ).astype(np.float64),
        minlength=maximum_id + 1
    )

    for record in records:

        hotspot_id = record["hotspot_id"]

        n = int(counts[hotspot_id])

        if n != record["pixels"]:
            fatal("Hotspot pixel count mismatch.")

        projected, geographic = geometries[hotspot_id]

        expected_area = n * pixel_area

        if not np.isclose(
            projected.area,
            expected_area,
            rtol=1e-6,
            atol=0.01
        ):
            fatal(
                f"Polygon area mismatch: {hotspot_id}"
            )

        center = projected.centroid

        lon, lat = warp_transform(
            reference["crs"],
            "EPSG:4326",
            [center.x],
            [center.y]
        )

        record.update({
            "area_ha": float(expected_area / 10000),
            "area_km2": float(expected_area / 1000000),
            "mean_baseline_ndvi": float(
                sums["baseline"][hotspot_id] / n
            ),
            "mean_recent_ndvi": float(
                sums["recent"][hotspot_id] / n
            ),
            "mean_ndvi_change": float(
                sums["change"][hotspot_id] / n
            ),
            "mean_ai_score": float(
                sums["score"][hotspot_id] / n
            ),
            "unknown_reference_fraction": float(
                unknown_counts[hotspot_id] / n
            ),
            "ndvi_increased_fraction": float(
                increased_counts[hotspot_id] / n
            ),
            "centroid_lon": float(lon[0]),
            "centroid_lat": float(lat[0]),
            "status": "candidate_unverified",
        })

        features.append({
            "type": "Feature",
            "geometry": mapping(geographic),
            "properties": dict(record)
        })

        centroids.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [
                    float(lon[0]),
                    float(lat[0])
                ]
            },
            "properties": dict(record)
        })

    return records, features, centroids


def save_json(path, data):

    with open(
        path, "w", encoding="utf-8"
    ) as f:

        json.dump(
            data, f,
            indent=2,
            allow_nan=False
        )


def plot_hotspots(raw, filtered, summary):

    cmap = ListedColormap([
        "#39734d",
        COLORS[1],
        COLORS[2],
        COLORS[3],
        "#999999"
    ])

    raw_display = raw.copy()
    raw_display[raw_display == 255] = 4

    filtered_display = filtered.copy()
    filtered_display[filtered_display == 255] = 4

    fig, axes = plt.subplots(
        1, 3, figsize=(19, 7)
    )

    axes[0].imshow(
        raw_display,
        cmap=cmap,
        vmin=0, vmax=4,
        interpolation="nearest"
    )

    axes[0].set_title(
        "Unfiltered detection categories"
    )

    axes[1].imshow(
        filtered_display,
        cmap=cmap,
        vmin=0, vmax=4,
        interpolation="nearest"
    )

    axes[1].set_title(
        "Spatially filtered hotspots"
    )

    for ax in axes[:2]:
        ax.axis("off")

    names = [
        "Both methods",
        "AI only",
        "NDVI only"
    ]

    values = [
        summary[CATEGORIES[i]]["retained_area_ha"]
        for i in [1, 2, 3]
    ]

    bars = axes[2].bar(
        names,
        values,
        color=[COLORS[i] for i in [1, 2, 3]]
    )

    axes[2].bar_label(
        bars,
        fmt="%.2f",
        padding=3
    )

    axes[2].set_ylim(
        0, max(values + [1]) * 1.2
    )

    axes[2].set_ylabel("Area (hectares)")
    axes[2].set_title("Retained candidate area")
    axes[2].tick_params(axis="x", rotation=20)

    fig.legend(
        handles=[
            Patch(color="#39734d", label="Neither"),
            Patch(color=COLORS[1], label="Both methods"),
            Patch(color=COLORS[2], label="AI only"),
            Patch(color=COLORS[3], label="NDVI only"),
            Patch(color="#999999", label="Excluded")
        ],
        loc="lower center",
        ncol=5
    )

    fig.suptitle(
        "ForestWatch-AI | Hybrid Hotspot Analysis",
        fontsize=17,
        fontweight="bold"
    )

    fig.text(
        0.5, 0.08,
        "Candidate detections only. "
        "Method agreement is not independent confirmation.",
        ha="center",
        fontsize=10
    )

    fig.tight_layout(
        rect=[0, 0.12, 1, 0.93]
    )

    fig.savefig(
        OUT_DIR / "hybrid_hotspots_map.png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--min-pixels",
        type=int,
        default=10
    )

    args = parser.parse_args()

    if args.min_pixels < 1:
        fatal("Minimum pixels must be positive.")

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("ForestWatch-AI - Hybrid Hotspot Extraction")
    print("=" * 60)

    arrays, masks, reference = load_inputs()

    if not np.isin(
        arrays["valid"], [0, 1]
    ).all():
        fatal("Invalid validity mask classes.")

    valid = (
        (arrays["valid"] == 1)
        & masks["valid"]
    )

    if not valid.any():
        fatal("No valid pixels.")

    for key in [
        "ai", "ndvi", "score",
        "baseline", "recent", "change"
    ]:

        if np.any(valid & ~masks[key]):
            fatal(f"Invalid input pixels: {key}")

    for key in ["ai", "ndvi"]:

        if not np.isin(
            arrays[key][valid], [0, 1]
        ).all():
            fatal(f"Unexpected classes: {key}")

    if not np.isin(
        arrays["labels"], [0, 1, 255]
    ).all():
        fatal("Invalid reference labels.")

    if np.any(
        (arrays["score"][valid] < 0)
        | (arrays["score"][valid] > 1)
    ):
        fatal("Invalid AI scores.")

    with open(
        OUT_DIR / "ai_inference_summary.json",
        encoding="utf-8"
    ) as f:

        inference = json.load(f)

    threshold = float(inference["threshold"])

    if not np.array_equal(
        arrays["ai"][valid] == 1,
        arrays["score"][valid] >= threshold
    ):
        fatal("AI threshold consistency failure.")

    crs = reference["crs"]

    if crs is None or not crs.is_projected:
        fatal("Projected CRS required.")

    if not np.isclose(
        crs.linear_units_factor[1], 1.0
    ):
        fatal("Metre-based CRS required.")

    t = reference["transform"]

    pixel_area = abs(
        t.a * t.e - t.b * t.d
    )

    if not np.isfinite(pixel_area) or pixel_area <= 0:
        fatal("Invalid pixel area.")

    ai = arrays["ai"] == 1
    ndvi = arrays["ndvi"] == 1

    categories = {
        1: valid & ai & ndvi,
        2: valid & ai & ~ndvi,
        3: valid & ~ai & ndvi,
    }

    raw = np.full(
        valid.shape, 255, dtype=np.uint8
    )

    raw[valid] = 0

    filtered = raw.copy()

    ids = np.zeros(
        valid.shape, dtype=np.int32
    )

    all_records = []
    summary = {}

    next_id = 1

    for category, candidate_mask in categories.items():

        raw[candidate_mask] = category

        retained, records, stats = extract_clusters(
            candidate_mask,
            category,
            args.min_pixels,
            next_id,
            ids
        )

        filtered[retained] = category

        next_id += len(records)

        all_records.extend(records)

        stats["raw_area_ha"] = (
            stats["raw_pixels"] * pixel_area / 10000
        )

        stats["retained_area_ha"] = (
            stats["retained_pixels"] * pixel_area / 10000
        )

        stats["removed_area_ha"] = (
            stats["removed_pixels"] * pixel_area / 10000
        )

        summary[CATEGORIES[category]] = stats

        print("\nCATEGORY:", CATEGORIES[category])
        print("Raw clusters:", stats["raw_clusters"])
        print("Retained clusters:", stats["retained_clusters"])
        print("Removed clusters:", stats["removed_clusters"])
        print("Raw pixels:", stats["raw_pixels"])
        print("Retained pixels:", stats["retained_pixels"])
        print(
            "Retained area:",
            f"{stats['retained_area_ha']:.2f} ha"
        )

    if np.any(
        (ids > 0) != np.isin(filtered, [1, 2, 3])
    ):
        fatal("Hotspot ID and category mismatch.")

    records, features, centroids = create_records(
        all_records,
        ids,
        arrays,
        reference,
        pixel_area
    )

    raster_outputs = [
        (
            PROC_DIR / "hybrid_categories_raw.tif",
            raw,
            255
        ),
        (
            PROC_DIR / "hybrid_categories_filtered.tif",
            filtered,
            255
        ),
        (
            PROC_DIR / "hybrid_hotspot_ids.tif",
            ids,
            0
        ),
    ]

    for path, array, nodata in raster_outputs:

        save_geotiff(
            path,
            array,
            FILES["ai"],
            nodata=nodata
        )

        if compare_grids(
            reference, grid_of(path)
        ):
            fatal(f"Output grid mismatch: {path}")

        with rasterio.open(path) as src:

            if not np.array_equal(
                src.read(1), array
            ):
                fatal(f"Raster read-back failed: {path}")

        print("Raster verified:", path.name)

    fields = [
        "hotspot_id",
        "category",
        "category_code",
        "pixels",
        "area_ha",
        "area_km2",
        "mean_baseline_ndvi",
        "mean_recent_ndvi",
        "mean_ndvi_change",
        "mean_ai_score",
        "unknown_reference_fraction",
        "ndvi_increased_fraction",
        "centroid_lon",
        "centroid_lat",
        "status",
    ]

    csv_path = OUT_DIR / "hybrid_hotspot_statistics.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(records)

    geojson_path = OUT_DIR / "hybrid_hotspots.geojson"

    save_json(
        geojson_path,
        {
            "type": "FeatureCollection",
            "features": features
        }
    )

    save_json(
        OUT_DIR / "hybrid_hotspot_centroids.geojson",
        {
            "type": "FeatureCollection",
            "features": centroids
        }
    )

    with open(
        geojson_path, encoding="utf-8"
    ) as f:

        saved = json.load(f)

    if len(saved["features"]) != len(records):
        fatal("GeoJSON feature count mismatch.")

    for feature in saved["features"]:

        geom = shape(feature["geometry"])

        if geom.is_empty or not geom.is_valid:
            fatal("Saved GeoJSON geometry is invalid.")

        xmin, ymin, xmax, ymax = geom.bounds

        if not (
            -180 <= xmin <= xmax <= 180
            and -90 <= ymin <= ymax <= 90
        ):
            fatal("Invalid geographic coordinates.")

    total_pixels = int((ids > 0).sum())

    if sum(r["pixels"] for r in records) != total_pixels:
        fatal("Final hotspot pixel accounting failed.")

    report = {
        "threshold": threshold,
        "minimum_cluster_pixels": args.min_pixels,
        "connectivity": 8,
        "polygon_connectivity": 4,
        "pixel_area_m2": float(pixel_area),
        "valid_pixels": int(valid.sum()),
        "total_hotspots": len(records),
        "total_retained_pixels": total_pixels,
        "total_retained_area_ha": (
            total_pixels * pixel_area / 10000
        ),
        "categories": summary,
        "all_geometries_valid": True,
        "threshold_modified": False,
        "independent_confirmation": False,
        "limitations": [
            "AI trained using NDVI-derived weak labels.",
            "Agreement is not independent confirmation.",
            "AI-only candidates require further validation.",
            "Spatial filtering does not establish correctness.",
            "Small genuine changes may be removed."
        ]
    }

    save_json(
        OUT_DIR / "hybrid_hotspot_summary.json",
        report
    )

    plot_hotspots(
        raw, filtered, summary
    )

    print("\nFINAL RESULTS")
    print("=" * 60)

    print("Total retained hotspots:", len(records))
    print("Total retained pixels:", total_pixels)
    print(
        "Total candidate area:",
        f"{report['total_retained_area_ha']:.2f} ha"
    )

    print("GeoJSON geometry validation: PASSED")
    print("Raster verification: PASSED")
    print("Pixel accounting: PASSED")

    print("\nLargest hotspots:")

    for record in sorted(
        records,
        key=lambda r: r["area_ha"],
        reverse=True
    )[:10]:

        print(
            f"ID {record['hotspot_id']:4d} | "
            f"{record['category']:15s} | "
            f"{record['area_ha']:8.2f} ha | "
            f"NDVI change: "
            f"{record['mean_ndvi_change']:+.3f}"
        )

    print("\nAll detections remain unverified candidates.")

    print("=" * 60)
    print("RESULT: HYBRID HOTSPOT EXTRACTION PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
