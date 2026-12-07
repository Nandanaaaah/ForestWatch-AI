
"""
ForestWatch-AI - Day 5
Centralized SQLite database builder.
"""

import csv
import json
import math
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
DB_DIR = ROOT / "database"
DB_PATH = DB_DIR / "forestwatch.db"
TEMP_PATH = DB_DIR / "forestwatch_build.tmp"


def load_json(filename):
    path = OUT / filename

    if not path.exists():
        raise FileNotFoundError(path)

    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def load_csv(filename):
    path = OUT / filename

    if not path.exists():
        raise FileNotFoundError(path)

    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def create_tables(conn):

    conn.executescript("""
    CREATE TABLE study_area (
        id INTEGER PRIMARY KEY,
        baseline_date TEXT NOT NULL,
        recent_date TEXT NOT NULL,
        crs TEXT NOT NULL,
        width INTEGER NOT NULL,
        height INTEGER NOT NULL,
        total_pixels INTEGER NOT NULL,
        valid_pixels INTEGER NOT NULL,
        total_area_km2 REAL NOT NULL,
        valid_area_km2 REAL NOT NULL,
        pixel_area_m2 REAL NOT NULL
    );

    CREATE TABLE ndvi_statistics (
        id INTEGER PRIMARY KEY,
        statistics_json TEXT NOT NULL
    );

    CREATE TABLE model_metrics (
        metric TEXT PRIMARY KEY,
        value REAL NOT NULL,
        evaluation_split TEXT NOT NULL,
        reference_type TEXT NOT NULL
    );

    CREATE TABLE inference_results (
        id INTEGER PRIMARY KEY,
        architecture TEXT,
        checkpoint_epoch INTEGER,
        threshold REAL,
        predicted_loss_pixels INTEGER,
        predicted_loss_area_ha REAL,
        predicted_loss_percentage REAL,
        inference_seconds REAL,
        report_json TEXT NOT NULL
    );

    CREATE TABLE comparison_statistics (
        region TEXT PRIMARY KEY,
        pixels INTEGER NOT NULL,
        area_ha REAL NOT NULL,
        area_km2 REAL NOT NULL,
        percentage_of_valid_area REAL NOT NULL
    );

    CREATE TABLE ndvi_hotspots (
        hotspot_id INTEGER PRIMARY KEY,
        pixels INTEGER NOT NULL,
        area_ha REAL NOT NULL,
        centroid_lon REAL NOT NULL,
        centroid_lat REAL NOT NULL,
        mean_ndvi_change REAL,
        geometry_json TEXT NOT NULL,
        properties_json TEXT NOT NULL,
        status TEXT NOT NULL
    );

    CREATE TABLE hybrid_hotspots (
        hotspot_id INTEGER PRIMARY KEY,
        category TEXT NOT NULL CHECK (
            category IN (
                'both_methods',
                'ai_only',
                'ndvi_only'
            )
        ),
        pixels INTEGER NOT NULL,
        area_ha REAL NOT NULL,
        centroid_lon REAL NOT NULL,
        centroid_lat REAL NOT NULL,
        mean_baseline_ndvi REAL,
        mean_recent_ndvi REAL,
        mean_ndvi_change REAL,
        mean_ai_score REAL,
        unknown_reference_fraction REAL,
        ndvi_increased_fraction REAL,
        geometry_json TEXT NOT NULL,
        status TEXT NOT NULL
    );

    CREATE TABLE project_metadata (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    );

    CREATE INDEX idx_hybrid_category
    ON hybrid_hotspots(category);

    CREATE INDEX idx_hybrid_area
    ON hybrid_hotspots(area_ha DESC);

    CREATE VIEW priority_hotspots AS
    SELECT *
    FROM hybrid_hotspots
    WHERE category = 'both_methods';

    CREATE VIEW hotspot_category_summary AS
    SELECT
        category,
        COUNT(*) AS hotspot_count,
        SUM(pixels) AS total_pixels,
        SUM(area_ha) AS total_area_ha
    FROM hybrid_hotspots
    GROUP BY category;
    """)


def geometry_lookup(data):

    if data.get("type") != "FeatureCollection":
        raise ValueError("Invalid GeoJSON collection.")

    result = {}

    for feature in data["features"]:

        hotspot_id = int(
            feature["properties"]["hotspot_id"]
        )

        if hotspot_id in result:
            raise ValueError("Duplicate hotspot ID.")

        geometry = feature["geometry"]

        if geometry["type"] not in (
            "Polygon", "MultiPolygon"
        ):
            raise ValueError("Unexpected geometry type.")

        result[hotspot_id] = geometry

    return result


def verify_coordinates(lon, lat):

    if not (-180 <= lon <= 180):
        raise ValueError("Invalid longitude.")

    if not (-90 <= lat <= 90):
        raise ValueError("Invalid latitude.")


def insert_metadata(conn, key, value):

    conn.execute(
        "INSERT INTO project_metadata VALUES (?, ?)",
        (
            key,
            json.dumps(value, allow_nan=False)
        )
    )


def main():

    print("=" * 60)
    print("ForestWatch-AI - Database Builder")
    print("=" * 60)

    DB_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLoading source reports...")

    inference = load_json("ai_inference_summary.json")
    comparison = load_json("ai_comparison_summary.json")
    hybrid = load_json("hybrid_hotspot_summary.json")
    evaluation = load_json("evaluation_metrics.json")
    training = load_json("training_summary.json")

    ndvi_rows = load_csv("hotspot_statistics.csv")
    hybrid_rows = load_csv("hybrid_hotspot_statistics.csv")

    change_stats = load_csv(
        "change_class_statistics.csv"
    )

    sensitivity = load_csv(
        "threshold_sensitivity.csv"
    )

    ndvi_geo = geometry_lookup(
        load_json("hotspots.geojson")
    )

    hybrid_geo = geometry_lookup(
        load_json("hybrid_hotspots.geojson")
    )

    if evaluation["split"] != "test":
        raise ValueError("Expected held-out test metrics.")

    if evaluation.get("smoke_test"):
        raise ValueError("Smoke-test results not allowed.")

    if training.get("smoke_test"):
        raise ValueError("Smoke-test model not allowed.")

    if not hybrid["all_geometries_valid"]:
        raise ValueError("Geometry validation failed.")

    if len(hybrid_rows) != hybrid["total_hotspots"]:
        raise ValueError("Hybrid hotspot count mismatch.")

    if len(ndvi_rows) != len(ndvi_geo):
        raise ValueError("NDVI geometry count mismatch.")

    if len(hybrid_rows) != len(hybrid_geo):
        raise ValueError("Hybrid geometry count mismatch.")

    if TEMP_PATH.exists():
        TEMP_PATH.unlink()

    conn = sqlite3.connect(TEMP_PATH)

    try:

        create_tables(conn)

        print("\nImporting study area...")

        conn.execute("""
            INSERT INTO study_area VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
        """, (
            1,
            "2019-08-29",
            "2026-09-28",
            inference["crs"],
            inference["width"],
            inference["height"],
            inference["total_pixels"],
            inference["valid_pixels"],
            inference["total_pixels"]
            * inference["pixel_area_m2"] / 1000000,
            inference["valid_area_km2"],
            inference["pixel_area_m2"]
        ))

        print("Importing NDVI statistics...")

        conn.execute(
            "INSERT INTO ndvi_statistics VALUES (?, ?)",
            (
                1,
                json.dumps({
                    "change_classes": change_stats,
                    "threshold_sensitivity": sensitivity
                })
            )
        )

        print("Importing model evaluation...")

        for metric, value in evaluation[
            "model_metrics"
        ].items():

            if isinstance(value, (int, float)):

                conn.execute("""
                    INSERT INTO model_metrics
                    VALUES (?, ?, ?, ?)
                """, (
                    metric,
                    float(value),
                    "held_out_test",
                    "NDVI-derived weak labels"
                ))

        print("Importing AI inference results...")

        conn.execute("""
            INSERT INTO inference_results VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
        """, (
            1,
            inference["architecture"],
            inference["checkpoint_epoch"],
            inference["threshold"],
            inference["predicted_loss_pixels"],
            inference["predicted_loss_area_ha"],
            inference["predicted_loss_percentage"],
            inference["inference_seconds"],
            json.dumps(inference, allow_nan=False)
        ))

        print("Importing comparison statistics...")

        for region, values in comparison[
            "region_statistics"
        ].items():

            conn.execute("""
                INSERT INTO comparison_statistics
                VALUES (?, ?, ?, ?, ?)
            """, (
                region,
                values["pixels"],
                values["area_ha"],
                values["area_km2"],
                values["percentage_of_valid_area"]
            ))

        print("Importing original NDVI hotspots...")

        for row in ndvi_rows:

            hotspot_id = int(row["hotspot_id"])
            lon = float(row["centroid_lon"])
            lat = float(row["centroid_lat"])

            verify_coordinates(lon, lat)

            conn.execute("""
                INSERT INTO ndvi_hotspots VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
            """, (
                hotspot_id,
                int(row["pixels"]),
                float(row["area_ha"]),
                lon,
                lat,
                float(row["mean_ndvi_change"]),
                json.dumps(ndvi_geo[hotspot_id]),
                json.dumps(row),
                "candidate_unverified"
            ))

        print("Importing hybrid hotspots...")

        for row in hybrid_rows:

            hotspot_id = int(row["hotspot_id"])
            lon = float(row["centroid_lon"])
            lat = float(row["centroid_lat"])

            verify_coordinates(lon, lat)

            conn.execute("""
                INSERT INTO hybrid_hotspots VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?
                )
            """, (
                hotspot_id,
                row["category"],
                int(row["pixels"]),
                float(row["area_ha"]),
                lon,
                lat,
                float(row["mean_baseline_ndvi"]),
                float(row["mean_recent_ndvi"]),
                float(row["mean_ndvi_change"]),
                float(row["mean_ai_score"]),
                float(row["unknown_reference_fraction"]),
                float(row["ndvi_increased_fraction"]),
                json.dumps(hybrid_geo[hotspot_id]),
                "candidate_unverified"
            ))

        print("Importing project metadata...")

        metadata = {
            "project_name": "ForestWatch-AI",
            "study_region": "Rondonia, Brazil",
            "database_version": 1,
            "created_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "training_summary": training,
            "evaluation_report": evaluation,
            "comparison_report": comparison,
            "hybrid_hotspot_report": hybrid,
            "independent_confirmation": False,
            "priority_category": "both_methods",
            "limitations": [
                "AI trained using NDVI-derived weak labels.",
                "Candidate loss is not confirmed deforestation.",
                "Unknown reference regions remain unverified.",
                "AI-only predictions may overestimate loss.",
                "Agreement is not independent confirmation.",
                "Seasonal and agricultural changes may affect results."
            ]
        }

        for key, value in metadata.items():
            insert_metadata(conn, key, value)

        print("\nDATABASE VERIFICATION")
        print("-" * 60)

        ndvi_count = conn.execute(
            "SELECT COUNT(*) FROM ndvi_hotspots"
        ).fetchone()[0]

        hybrid_count = conn.execute(
            "SELECT COUNT(*) FROM hybrid_hotspots"
        ).fetchone()[0]

        priority_count = conn.execute(
            "SELECT COUNT(*) FROM priority_hotspots"
        ).fetchone()[0]

        if ndvi_count != len(ndvi_rows):
            raise ValueError("NDVI database count mismatch.")

        if hybrid_count != hybrid["total_hotspots"]:
            raise ValueError("Hybrid database count mismatch.")

        if priority_count != hybrid["categories"][
            "both_methods"
        ]["retained_clusters"]:
            raise ValueError("Priority count mismatch.")

        category_rows = conn.execute("""
            SELECT *
            FROM hotspot_category_summary
            ORDER BY category
        """).fetchall()

        if {r[0] for r in category_rows} != {
            key for key, value in hybrid["categories"].items()
            if value["retained_clusters"] > 0
        }:
            raise ValueError("Category mismatch.")

        for category, n, pixels, area in category_rows:

            expected = hybrid["categories"][category]

            if n != expected["retained_clusters"]:
                raise ValueError("Category count mismatch.")

            if pixels != expected["retained_pixels"]:
                raise ValueError("Category pixel mismatch.")

            if not math.isclose(
                area,
                expected["retained_area_ha"],
                rel_tol=1e-8,
                abs_tol=0.001
            ):
                raise ValueError("Category area mismatch.")

        total_pixels, total_area = conn.execute("""
            SELECT SUM(pixels), SUM(area_ha)
            FROM hybrid_hotspots
        """).fetchone()

        if total_pixels != hybrid["total_retained_pixels"]:
            raise ValueError("Total pixel mismatch.")

        if not math.isclose(
            total_area,
            hybrid["total_retained_area_ha"],
            rel_tol=1e-8,
            abs_tol=0.001
        ):
            raise ValueError("Total area mismatch.")

        conn.commit()

        integrity = conn.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0]

        if integrity != "ok":
            raise ValueError("Database integrity failure.")

        print("NDVI hotspots:", ndvi_count)
        print("Hybrid hotspots:", hybrid_count)
        print("Priority hotspots:", priority_count)

        print("\nCATEGORY SUMMARY")

        for category, n, pixels, area in category_rows:

            print(
                f"{category:15s} | "
                f"{n:4d} hotspots | "
                f"{area:10.2f} ha"
            )

        print("\nDatabase integrity: PASSED")
        print("Hotspot counts: PASSED")
        print("Pixel accounting: PASSED")
        print("Area accounting: PASSED")

    except Exception:

        conn.rollback()
        raise

    finally:

        conn.close()

    # Replace the existing database only after
    # the new database passes all verification.
    TEMP_PATH.replace(DB_PATH)

    print("\nDatabase saved:", DB_PATH)

    print(
        "Database size:",
        f"{DB_PATH.stat().st_size / 1048576:.2f} MB"
    )

    print("=" * 60)
    print("RESULT: DATABASE BUILD PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
