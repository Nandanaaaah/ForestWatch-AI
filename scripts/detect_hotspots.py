"""
ForestWatch AI - Day 3, Script 2: detect potential vegetation-loss hotspots.

A pixel becomes a "candidate" only if ALL of these are true:
  - valid and comparable in both years
  - baseline (2019) NDVI   >= BASELINE_NDVI_MIN
  - NDVI change            <= CHANGE_MAX
  - final (2026) NDVI      <= FINAL_NDVI_MAX
  - baseline SCL class     == BASELINE_SCL_CLASS (4 = vegetation)
Candidates are grouped into clusters (8-neighbour connectivity); clusters
smaller than MIN_CLUSTER_PIXELS are removed as probable noise.

ALL THRESHOLDS ARE EXPERIMENTAL and not calibrated against ground truth.
Hotspots are CANDIDATES for inspection, not confirmed deforestation. They
include crop harvest, pasture management, fire scars and seasonal effects.

Run from project root:  python scripts\\detect_hotspots.py
"""

import csv
import json
import sys
import traceback

import numpy as np
from numpy.ma import ids
import rasterio
from rasterio.features import shapes
from rasterio.warp import transform as warp_transform
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from common import (PROC_DIR, OUT_DIR, fatal, pct, discover, grid_of,
                    compare_grids, save_geotiff)

# ------------------------------------------------------------ settings
BASELINE_NDVI_MIN = 0.65
CHANGE_MAX = -0.20
FINAL_NDVI_MAX = 0.60
BASELINE_SCL_CLASS = 4
MIN_CLUSTER_PIXELS = 10        # ~0.1 ha at 10 m pixels
N_EXAMPLES = 4                 # largest hotspots shown in the zoom figure

FILES = {"NDVI 2019": PROC_DIR / "ndvi_2019.tif",
         "NDVI 2026": PROC_DIR / "ndvi_2026.tif",
         "NDVI change": PROC_DIR / "ndvi_change.tif",
         "comparable mask": PROC_DIR / "ndvi_comparable_mask.tif",
         "SCL 2019": PROC_DIR / "scl_2019.tif"}
CHANGE_FILE = FILES["NDVI change"]

OUT_UNF = PROC_DIR / "hotspot_candidates_unfiltered.tif"
OUT_FIL = PROC_DIR / "hotspot_candidates_filtered.tif"
OUT_IDS = PROC_DIR / "hotspot_ids.tif"
OUT_CSV = OUT_DIR / "hotspot_statistics.csv"
OUT_POLY = OUT_DIR / "hotspots.geojson"
OUT_PTS = OUT_DIR / "hotspot_centroids.geojson"
OUT_PNG = OUT_DIR / "hotspot_overlay.png"
OUT_EX = OUT_DIR / "hotspot_examples.png"

CSV_FIELDS = ["hotspot_id", "pixels", "area_ha", "mean_baseline_ndvi",
              "mean_final_ndvi", "mean_ndvi_change", "centroid_lon",
              "centroid_lat", "centroid_x_m", "centroid_y_m"]


# ------------------------------------------------------------- helpers
def read_float(path):
    with rasterio.open(path) as s:
        a = s.read(1).astype("float64")
        ok = s.read_masks(1) > 0
        nod = s.nodata
    good = np.isfinite(a) & ok
    if nod is not None and np.isfinite(nod):
        good &= a != nod
    a[~good] = np.nan
    return a


def read_raw(path):
    with rasterio.open(path) as s:
        return s.read(1)


def pixel_area_m2(path):
    with rasterio.open(path) as s:
        t, crs = s.transform, s.crs
    unit = str(getattr(crs, "linear_units", "")).lower() if crs else ""
    if crs is None or not crs.is_projected or ("metre" not in unit and "meter" not in unit):
        fatal(f"CRS {crs} is not projected in metres - areas would be wrong")
    return abs(t.a * t.e - t.b * t.d)


def verify_saved(path, expected, ref):
    problems = compare_grids(ref, grid_of(path))
    with rasterio.open(path) as s:
        same = np.array_equal(s.read(1), expected)
        info = (f"dtype={s.dtypes[0]} nodata={s.nodata} "
                f"compress={s.profile.get('compress')}")
    status = "OK" if (not problems and same) else f"PROBLEM {problems} identical={same}"
    print(f"   {path.name}  {info}  [{status}]")
    if problems or not same:
        fatal(f"Saved file failed verification: {path}")


def load_background(year, ref):
    """True-colour picture for one year: the TCI file, else B04/B03/B02.
    Returns (rgb array or None, description)."""
    files, _ = discover(year)
    try:
        if "TCI" in files and not compare_grids(ref, grid_of(files["TCI"])):
            with rasterio.open(files["TCI"]) as s:
                if s.count >= 3:
                    d = np.nan_to_num(s.read([1, 2, 3]).astype("float64"), nan=0.0)
                    mx = d.max()
                    if mx > 255.5:
                        d = d / max(np.percentile(d, 99), 1e-9)
                    elif mx > 1.001:
                        d = d / 255.0
                    return np.clip(np.moveaxis(d, 0, 2), 0, 1), "true-colour file"
        if all(b in files for b in ("B04", "B03", "B02")):
            bands = []
            for b in ("B04", "B03", "B02"):
                if compare_grids(ref, grid_of(files[b])):
                    raise ValueError(f"{b} grid differs")
                bands.append(read_float(files[b]))
            d = np.dstack(bands)
            lo, hi = np.nanpercentile(d, 2), np.nanpercentile(d, 98)
            return np.clip(np.nan_to_num((d - lo) / (hi - lo)), 0, 1), "B04/B03/B02 stretch"
    except Exception as exc:
        print(f"   [WARN] background for {year} failed: {exc}")
    print(f"   [WARN] no usable true-colour image for {year}; grey background used")
    return None, "none"


def ring_to_wgs84(ring, crs):
    xs, ys = [p[0] for p in ring], [p[1] for p in ring]
    lon, lat = warp_transform(crs, "EPSG:4326", xs, ys)
    return [[round(x, 7), round(y, 7)] for x, y in zip(lon, lat)]


# ---------------------------------------------------------------- main
def main():
    print("=" * 68)
    print("ForestWatch AI - Day 3: hotspot (candidate) detection")
    print("=" * 68)
    print("EXPERIMENTAL thresholds: baseline NDVI >= %.2f | change <= %.2f | "
          "final NDVI <= %.2f | baseline SCL == %d | min cluster %d px"
          % (BASELINE_NDVI_MIN, CHANGE_MAX, FINAL_NDVI_MAX,
             BASELINE_SCL_CLASS, MIN_CLUSTER_PIXELS))

    # ---- 1. inputs and grid verification
    for name, p in FILES.items():
        if not p.exists():
            fatal(f"{name} not found: {p}\n   Run preprocess.py and calculate_ndvi.py first.")
    ref = grid_of(CHANGE_FILE)
    for name, p in FILES.items():
        probs = compare_grids(ref, grid_of(p))
        print(f"   {name:16s} {'grid OK' if not probs else 'MISMATCH: ' + '; '.join(probs)}")
        if probs:
            fatal(f"{name} is not aligned with the NDVI change raster")
    with rasterio.open(CHANGE_FILE) as s:
        t, crs = s.transform, s.crs
    px = pixel_area_m2(CHANGE_FILE)
    print(f"Pixel area from affine transform: {px:.4f} m2 "
          f"({MIN_CLUSTER_PIXELS} px = {MIN_CLUSTER_PIXELS * px / 1e4:.3f} ha)")

    # ---- 2. read data, define valid pixels
    n19 = read_float(FILES["NDVI 2019"])
    n26 = read_float(FILES["NDVI 2026"])
    ch = read_float(CHANGE_FILE)
    comp = read_raw(FILES["comparable mask"])
    scl = read_raw(FILES["SCL 2019"])
    shape, total = ch.shape, ch.size

    valid = (comp == 1) & np.isfinite(n19) & np.isfinite(n26) & np.isfinite(ch)
    n_valid = int(valid.sum())
    print(f"\nValid comparable pixels: {n_valid:,} of {total:,} ({pct(n_valid, total).strip()})")
    if n_valid == 0:
        fatal("No valid pixels")
    diff = np.abs(ch[valid] - (n26[valid] - n19[valid]))
    print(f"Consistency: max |change - (NDVI2026 - NDVI2019)| = {diff.max():.2e}")
    if diff.max() > 1e-4:
        print("   [WARN] ndvi_change.tif is not equal to NDVI2026 - NDVI2019")

    # ---- 3. criteria
    with np.errstate(invalid="ignore"):
        crit = [(f"baseline NDVI >= {BASELINE_NDVI_MIN}", valid & (n19 >= BASELINE_NDVI_MIN)),
                (f"NDVI change <= {CHANGE_MAX}", valid & (ch <= CHANGE_MAX)),
                (f"final NDVI <= {FINAL_NDVI_MAX}", valid & (n26 <= FINAL_NDVI_MAX)),
                (f"baseline SCL == {BASELINE_SCL_CLASS}", valid & (scl == BASELINE_SCL_CLASS))]
    print("\n### Each criterion alone (within valid pixels)")
    for name, m in crit:
        print(f"   {name:28s} {int(m.sum()):10,d} {pct(m.sum(), n_valid)}")
    print("\n### Cumulative funnel")
    cand = valid.copy()
    print(f"   {'valid comparable pixels':28s} {int(cand.sum()):10,d}")
    for name, m in crit:
        cand &= m
        print(f"   + {name:26s} {int(cand.sum()):10,d} {pct(cand.sum(), n_valid)}")
    n_cand = int(cand.sum())

    # ---- 4. clustering (8-neighbour) and size filter
    labels, n_all = ndimage.label(cand, structure=np.ones((3, 3), dtype=int))
    sizes = np.bincount(labels.ravel(), minlength=n_all + 1)
    keep_old = np.where(sizes[1:] >= MIN_CLUSTER_PIXELS)[0] + 1
    keep_old = keep_old[np.argsort(-sizes[keep_old], kind="stable")]   # largest first
    n_ret = len(keep_old)
    lut = np.zeros(n_all + 1, dtype=np.int32)
    lut[keep_old] = np.arange(1, n_ret + 1, dtype=np.int32)
    ids = lut[labels]                       # 0 = background, 1..n = hotspot IDs
    filtered = ids > 0
    n_fil = int(filtered.sum())

    print("\n### Clustering (8-neighbour connectivity)")
    print(f"   candidate pixels (unfiltered):   {n_cand:10,d}  in {n_all:,} clusters")
    print(f"   retained (>= {MIN_CLUSTER_PIXELS} px):          {n_fil:10,d}  in {n_ret:,} clusters")
    print(f"   removed by size filter:          {n_cand - n_fil:10,d} px in {n_all - n_ret:,} clusters")
    if n_cand:
        print(f"   removed share of candidate pixels: {100 * (n_cand - n_fil) / n_cand:.2f}%")
        print("   cluster size distribution (all clusters, before filtering):")
        for lo, hi in ((1, 1), (2, 4), (5, 9), (10, 19), (20, 49), (50, 99), (100, None)):
            sel = (sizes[1:] >= lo) & ((sizes[1:] <= hi) if hi else True)
            lab = f"{lo}-{hi}" if hi and hi != lo else (f"{lo}" if hi else f"{lo}+")
            print(f"      {lab:>7s} px: {int(sel.sum()):8,d} clusters")
    print(f"   retained area: {n_fil * px / 1e4:.2f} ha "
          f"({100 * n_fil / n_valid:.3f}% of valid pixels)")

    # ---- 5. per-hotspot statistics
    rows = []
    if n_ret:
        flat = ids.ravel()
        cnt = np.bincount(flat, minlength=n_ret + 1)[1:].astype("float64")

        def mean_by(values):
            w = np.where(filtered, values, 0.0).ravel()
            return np.bincount(flat, weights=w, minlength=n_ret + 1)[1:] / cnt

        rr, cc = np.nonzero(filtered)
        lab = ids[rr, cc]
        row_m = np.bincount(lab, weights=rr, minlength=n_ret + 1)[1:] / cnt
        col_m = np.bincount(lab, weights=cc, minlength=n_ret + 1)[1:] / cnt
        xs, ys = t * (col_m + 0.5, row_m + 0.5)          # pixel centres -> map coords
        lon, lat = warp_transform(crs, "EPSG:4326", list(xs), list(ys))
        m19, m26, mch = mean_by(n19), mean_by(n26), mean_by(ch)
        for i in range(n_ret):
            rows.append({"hotspot_id": i + 1, "pixels": int(cnt[i]),
                         "area_ha": round(cnt[i] * px / 1e4, 4),
                         "mean_baseline_ndvi": round(float(m19[i]), 4),
                         "mean_final_ndvi": round(float(m26[i]), 4),
                         "mean_ndvi_change": round(float(mch[i]), 4),
                         "centroid_lon": round(lon[i], 7), "centroid_lat": round(lat[i], 7),
                         "centroid_x_m": round(float(xs[i]), 2),
                         "centroid_y_m": round(float(ys[i]), 2)})
        print("\n### Largest hotspots")
        print(f"   {'id':>4s}{'px':>8s}{'ha':>9s}{'NDVI19':>8s}{'NDVI26':>8s}{'change':>8s}"
              f"{'lon':>12s}{'lat':>12s}")
        for r in rows[:8]:
            print(f"   {r['hotspot_id']:4d}{r['pixels']:8d}{r['area_ha']:9.2f}"
                  f"{r['mean_baseline_ndvi']:8.3f}{r['mean_final_ndvi']:8.3f}"
                  f"{r['mean_ndvi_change']:8.3f}{r['centroid_lon']:12.5f}{r['centroid_lat']:12.5f}")
        if len(rows) > 8:
            print(f"   ... {len(rows) - 8} more in the CSV")
    else:
        print("\n   No hotspots retained with these thresholds. Files are still written (empty).")

    # ---- 6. CSV + GeoJSON (WGS84)
    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)

    by_id = {r["hotspot_id"]: r for r in rows}
    props = lambda r: {**{k: r[k] for k in CSV_FIELDS},
                       "status": "candidate - unverified"}
    polys = {}
    if n_ret:
        for geom, val in shapes(ids, mask=filtered, transform=t, connectivity=4):
            polys.setdefault(int(round(val)), []).append(
                [ring_to_wgs84(ring, crs) for ring in geom["coordinates"]])
    poly_feats, pt_feats = [], []
    for hid, r in by_id.items():
        parts = polys.get(hid, [])
        geom = ({"type": "Polygon", "coordinates": parts[0]} if len(parts) == 1
                else {"type": "MultiPolygon", "coordinates": parts})
        poly_feats.append({"type": "Feature", "properties": props(r), "geometry": geom})
        pt_feats.append({"type": "Feature", "properties": props(r),
                         "geometry": {"type": "Point",
                                      "coordinates": [r["centroid_lon"], r["centroid_lat"]]}})
    for path, feats in ((OUT_POLY, poly_feats), (OUT_PTS, pt_feats)):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": feats}, f)

    # AOI corners in WGS84 as a sanity check of the coordinate transform
    b = ref["bounds"]
    cx, cy = [b[0], b[2], b[0], b[2]], [b[1], b[1], b[3], b[3]]
    clon, clat = warp_transform(crs, "EPSG:4326", cx, cy)
    print(f"\nAOI in WGS84: lon {min(clon):.5f} to {max(clon):.5f}, "
          f"lat {min(clat):.5f} to {max(clat):.5f}")
    if rows:
        inside = all(min(clon) - 0.01 <= r["centroid_lon"] <= max(clon) + 0.01 and
                     min(clat) - 0.01 <= r["centroid_lat"] <= max(clat) + 0.01 for r in rows)
        print(f"All hotspot centroids inside AOI: {'yes' if inside else 'NO - CHECK CRS'}")

    # ---- 7. rasters (255 = invalid/NoData, 0 = valid non-candidate, 1 = candidate)
    print("\n### Saving rasters")
    unf_arr = np.full(shape, 255, np.uint8)
    unf_arr[valid] = 0
    unf_arr[cand] = 1
    fil_arr = np.full(shape, 255, np.uint8)
    fil_arr[valid] = 0
    fil_arr[filtered] = 1
    save_geotiff(OUT_UNF, unf_arr, CHANGE_FILE, nodata=255)
    save_geotiff(OUT_FIL, fil_arr, CHANGE_FILE, nodata=255)
    save_geotiff(OUT_IDS, ids.astype(np.int32), CHANGE_FILE, nodata=0)
    verify_saved(OUT_UNF, unf_arr, ref)
    verify_saved(OUT_FIL, fil_arr, ref)
    verify_saved(OUT_IDS, ids.astype(np.int32), ref)
    for p in (OUT_CSV, OUT_POLY, OUT_PTS):
        print(f"   {p}")

    # ---- 8. figures
    print("\n### Figures")
    bg19, d19 = load_background("2019", ref)
    bg26, d26 = load_background("2026", ref)
    print(f"   backgrounds: 2019={d19}, 2026={d26}")
    grey = np.full(shape + (3,), 0.5)
    bd = ref["bounds"]
    extent = (bd[0], bd[2], bd[1], bd[3])
    red = ListedColormap(["#ff0000"])
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.8))
    for ax, bg, lbl in ((axes[0], bg19, "2019-08-29"), (axes[1], bg26, "2026-09-28")):
        ax.imshow(bg if bg is not None else grey, extent=extent)
        ax.imshow(np.ma.masked_where(~filtered, np.ones(shape)), cmap=red, alpha=0.75,
                  extent=extent, interpolation="nearest")
        ax.set_title(f"{lbl} + candidate hotspots (red)")
        ax.ticklabel_format(style="plain", useOffset=False)
        ax.tick_params(labelsize=7)
    fig.suptitle(f"{n_ret} candidate clusters, {n_fil * px / 1e4:.1f} ha  |  "
                 f"EXPERIMENTAL thresholds, unverified candidates")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=140)
    plt.close(fig)
    print(f"   {OUT_PNG}")

    k = min(N_EXAMPLES, n_ret)
    if k:
        fig, axes = plt.subplots(k, 2, figsize=(9, 4.2 * k), squeeze=False)
        for i in range(k):
            r_idx, c_idx = np.nonzero(ids == i + 1)
            m = 30
            r0, r1 = max(r_idx.min() - m, 0), min(r_idx.max() + m + 1, shape[0])
            c0, c1 = max(c_idx.min() - m, 0), min(c_idx.max() + m + 1, shape[1])
            for j, (bg, lbl) in enumerate(((bg19, "2019"), (bg26, "2026"))):
                ax = axes[i, j]
                ax.imshow((bg if bg is not None else grey)[r0:r1, c0:c1],
                          extent=(c0 - .5, c1 - .5, r1 - .5, r0 - .5))
                ax.contour(np.arange(c0, c1), np.arange(r0, r1),
                           (ids[r0:r1, c0:c1] == i + 1).astype(float),
                           levels=[0.5], colors="red", linewidths=1.2)
                ax.set_title(f"Hotspot {i + 1} ({rows[i]['area_ha']:.2f} ha) - {lbl}", fontsize=9)
                ax.set_xticks([]); ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(OUT_EX, dpi=120)
        plt.close(fig)
        print(f"   {OUT_EX}  (look at these: do they look like cleared land?)")

    print("\n" + "=" * 68)
    print("LIMITATIONS:")
    print(" - Candidates are NOT confirmed deforestation. Thresholds are experimental.")
    print(" - SCL class 4 includes crops and pasture; 'vegetation loss' may be harvest,")
    print("   grazing, burning or seasonal change. Forest vs non-forest is not separated.")
    print(" - SCL is 20 m data resampled to 10 m; clouds/shadows were excluded earlier,")
    print("   so real change under them is missed.")
    print(" - Size filter removes small clearings; the centroid can lie outside a")
    print("   non-convex shape. GeoJSON uses WGS84 (EPSG:4326).")
    print("=" * 68)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        traceback.print_exc()
        print(f"\n[FATAL] Unexpected error: {exc}")
        sys.exit(1)