
"""
ForestWatch-AI - Day 5
Read-only SQLite backend for dashboard integration.
"""

import json
import sqlite3
import math
from pathlib import Path
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "database" / "forestwatch.db"

CATEGORIES = (
    "both_methods",
    "ai_only",
    "ndvi_only"
)


# ============================================================
# DATABASE CONNECTION
# ============================================================

@contextmanager
def get_connection():

    if not DB_PATH.exists():
        raise FileNotFoundError(
            "Database missing. Run build_database.py first."
        )

    conn = sqlite3.connect(
        DB_PATH.resolve().as_uri() + "?mode=ro",
        uri=True
    )

    conn.row_factory = sqlite3.Row

    try:
        yield conn
    finally:
        conn.close()


def query_all(sql, params=()):

    with get_connection() as conn:

        rows = conn.execute(
            sql, params
        ).fetchall()

        return [dict(row) for row in rows]


def query_one(sql, params=()):

    with get_connection() as conn:

        row = conn.execute(
            sql, params
        ).fetchone()

        return dict(row) if row else None


# ============================================================
# STUDY AREA
# ============================================================

def get_study_area():

    return query_one(
        "SELECT * FROM study_area WHERE id = 1"
    )


# ============================================================
# NDVI STATISTICS
# ============================================================

def get_ndvi_statistics():

    row = query_one(
        "SELECT statistics_json FROM ndvi_statistics"
    )

    return json.loads(row["statistics_json"])


# ============================================================
# MODEL PERFORMANCE
# ============================================================

def get_model_metrics():

    rows = query_all(
        "SELECT * FROM model_metrics"
    )

    return {
        row["metric"]: row["value"]
        for row in rows
    }


def get_inference_results():

    row = query_one(
        "SELECT report_json FROM inference_results"
    )

    return json.loads(row["report_json"])


# ============================================================
# COMPARATIVE ANALYSIS
# ============================================================

def get_comparison_statistics():

    rows = query_all(
        "SELECT * FROM comparison_statistics"
    )

    return {
        row["region"]: row
        for row in rows
    }


def get_category_summary():

    return query_all("""
        SELECT *
        FROM hotspot_category_summary
        ORDER BY total_area_ha DESC
    """)


# ============================================================
# HOTSPOT FILTERING
# ============================================================

def get_hotspots(
    category=None,
    min_area=0.0,
    max_area=None,
    limit=None
):

    min_area = float(min_area)

    if not math.isfinite(min_area) or min_area < 0:
        raise ValueError("Invalid minimum area.")

    sql = """
        SELECT *
        FROM hybrid_hotspots
        WHERE area_ha >= ?
    """

    params = [min_area]

    if category is not None:

        if category not in CATEGORIES:
            raise ValueError("Invalid hotspot category.")

        sql += " AND category = ?"
        params.append(category)

    if max_area is not None:

        max_area = float(max_area)

        if not math.isfinite(max_area):
            raise ValueError("Invalid maximum area.")

        if max_area < min_area:
            raise ValueError(
                "Maximum area is below minimum area."
            )

        sql += " AND area_ha <= ?"
        params.append(max_area)

    sql += " ORDER BY area_ha DESC, hotspot_id ASC"

    if limit is not None:

        if not isinstance(limit, int) or limit < 1:
            raise ValueError("Invalid result limit.")

        sql += " LIMIT ?"
        params.append(limit)

    return query_all(sql, params)


def get_priority_hotspots(limit=None):

    return get_hotspots(
        category="both_methods",
        limit=limit
    )


def get_hotspot_by_id(hotspot_id):

    return query_one("""
        SELECT *
        FROM hybrid_hotspots
        WHERE hotspot_id = ?
    """, (int(hotspot_id),))


def get_ndvi_hotspots():

    return query_all("""
        SELECT *
        FROM ndvi_hotspots
        ORDER BY area_ha DESC
    """)


# ============================================================
# GEOJSON FOR INTERACTIVE MAP
# ============================================================

def rows_to_geojson(rows):

    features = []

    for row in rows:

        properties = dict(row)

        geometry = json.loads(
            properties.pop("geometry_json")
        )

        features.append({
            "type": "Feature",
            "geometry": geometry,
            "properties": properties
        })

    return {
        "type": "FeatureCollection",
        "features": features
    }


def get_hotspot_geojson(
    category=None,
    min_area=0.0,
    max_area=None
):

    rows = get_hotspots(
        category=category,
        min_area=min_area,
        max_area=max_area
    )

    return rows_to_geojson(rows)


def get_ndvi_geojson():

    return rows_to_geojson(
        get_ndvi_hotspots()
    )


# ============================================================
# PROJECT METADATA
# ============================================================

def get_metadata():

    rows = query_all(
        "SELECT * FROM project_metadata"
    )

    return {
        row["key"]: json.loads(row["value"])
        for row in rows
    }


def get_limitations():

    return get_metadata().get(
        "limitations", []
    )


# ============================================================
# DASHBOARD SUMMARY
# ============================================================

def get_dashboard_summary():

    study = get_study_area()
    inference = get_inference_results()
    metrics = get_model_metrics()
    categories = get_category_summary()

    category_map = {
        row["category"]: row
        for row in categories
    }

    priority = category_map.get(
        "both_methods", {}
    )

    return {
        "project": "ForestWatch-AI",
        "study_region": "Rondonia, Brazil",
        "baseline_date": study["baseline_date"],
        "recent_date": study["recent_date"],
        "total_area_km2": study["total_area_km2"],
        "valid_area_km2": study["valid_area_km2"],
        "ai_candidate_area_ha": inference[
            "predicted_loss_area_ha"
        ],
        "ai_candidate_percentage": inference[
            "predicted_loss_percentage"
        ],
        "threshold": inference["threshold"],
        "total_hotspots": sum(
            row["hotspot_count"]
            for row in categories
        ),
        "total_retained_area_ha": sum(
            row["total_area_ha"]
            for row in categories
        ),
        "priority_hotspots": priority.get(
            "hotspot_count", 0
        ),
        "priority_area_ha": priority.get(
            "total_area_ha", 0.0
        ),
        "test_precision": metrics["precision"],
        "test_recall": metrics["recall"],
        "test_f1": metrics["f1"],
        "test_iou": metrics["iou"],
        "test_accuracy": metrics["accuracy"],
        "reference_type": "NDVI-derived weak labels",
        "independent_confirmation": False,
        "limitations": get_limitations()
    }


# ============================================================
# BACKEND SELF-TEST
# ============================================================

def check(condition, message):

    if not condition:
        raise RuntimeError("FAILED: " + message)

    print("[PASS]", message)


def main():

    print("=" * 60)
    print("ForestWatch-AI - Backend Verification")
    print("=" * 60)

    with get_connection() as conn:

        integrity = conn.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0]

    check(
        integrity == "ok",
        "Database integrity"
    )

    study = get_study_area()

    check(
        study["valid_pixels"] == 1610284,
        "Study area retrieval"
    )

    ndvi = get_ndvi_statistics()

    check(
        "change_classes" in ndvi,
        "NDVI statistics retrieval"
    )

    metrics = get_model_metrics()

    check(
        0 <= metrics["f1"] <= 1,
        "Model metrics retrieval"
    )

    inference = get_inference_results()

    check(
        math.isclose(
            inference["threshold"], 0.2
        ),
        "Original model threshold preserved"
    )

    comparison = get_comparison_statistics()

    check(
        "ai_only_unfiltered" in comparison,
        "Comparison statistics retrieval"
    )

    hotspots = get_hotspots()

    check(
        len(hotspots) == 981,
        "All 981 hybrid hotspots retrieved"
    )

    priority = get_priority_hotspots()

    check(
        len(priority) == 98,
        "All 98 priority hotspots retrieved"
    )

    check(
        len(get_hotspots("ai_only")) == 869,
        "AI-only category filter"
    )

    check(
        len(get_hotspots("ndvi_only")) == 14,
        "NDVI-only category filter"
    )

    check(
        len(get_ndvi_hotspots()) == 104,
        "Original NDVI hotspots retrieved"
    )

    large = get_hotspots(min_area=1.0)

    check(
        all(r["area_ha"] >= 1.0 for r in large),
        "Minimum area filter"
    )

    small = get_hotspots(max_area=1.0)

    check(
        all(r["area_ha"] <= 1.0 for r in small),
        "Maximum area filter"
    )

    check(
        len(get_priority_hotspots(limit=5)) == 5,
        "Result limit"
    )

    check(
        get_hotspot_by_id(
            hotspots[0]["hotspot_id"]
        ) is not None,
        "Individual hotspot retrieval"
    )

    geojson = get_hotspot_geojson(
        category="both_methods"
    )

    check(
        len(geojson["features"]) == 98,
        "Priority GeoJSON generation"
    )

    check(
        all(
            f["geometry"]["type"] in (
                "Polygon", "MultiPolygon"
            )
            for f in geojson["features"]
        ),
        "GeoJSON geometry types"
    )

    check(
        len(get_ndvi_geojson()["features"]) == 104,
        "NDVI GeoJSON generation"
    )

    check(
        len(get_limitations()) > 0,
        "Scientific limitations retrieval"
    )

    summary = get_dashboard_summary()

    check(
        math.isclose(
            summary["priority_area_ha"],
            127.55047142579507,
            abs_tol=0.001
        ),
        "Priority candidate area"
    )

    check(
        summary["independent_confirmation"] is False,
        "Unverified candidate status preserved"
    )

    print("\nDASHBOARD SUMMARY")
    print("-" * 60)

    print(json.dumps(summary, indent=2))

    print("\nTOP 5 PRIORITY HOTSPOTS")
    print("-" * 60)

    for row in get_priority_hotspots(limit=5):

        print(
            f"ID {row['hotspot_id']:4d} | "
            f"{row['area_ha']:8.2f} ha | "
            f"NDVI change: "
            f"{row['mean_ndvi_change']:+.3f}"
        )

    print("=" * 60)
    print("RESULT: BACKEND VERIFICATION PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
