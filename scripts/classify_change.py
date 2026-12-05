"""
ForestWatch AI - Day 3, Script 1: classify NDVI change into 5 classes.

Class 0 = excluded (not comparable), 1 = severe loss, 2 = moderate loss,
3 = relatively stable, 4 = moderate gain, 5 = strong gain.

IMPORTANT: these classes describe a change in NDVI, a vegetation-greenness
index. They are NOT confirmed land-cover change. Seasonal differences
(Aug 29 vs Sep 28), haze, crop cycles and regrowth also change NDVI.

Run from project root:  python scripts\\classify_change.py
"""

import csv
import sys
import traceback

import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from common import (PROC_DIR, OUT_DIR, fatal, pct, grid_of, compare_grids,
                    save_geotiff)

# ------------------------------------------------------------ settings
# You can change these. Boundaries: class 1 is "<= SEVERE_LOSS",
# class 2 is "> SEVERE_LOSS and <= MODERATE_LOSS", class 3 is between
# MODERATE_LOSS and MODERATE_GAIN (both exclusive), class 4 is
# ">= MODERATE_GAIN and < STRONG_GAIN", class 5 is ">= STRONG_GAIN".
SEVERE_LOSS = -0.25
MODERATE_LOSS = -0.10
MODERATE_GAIN = 0.10
STRONG_GAIN = 0.25
SENSITIVITY_THRESHOLDS = [-0.10, -0.15, -0.20, -0.25, -0.30]  # "change <= t"

CHANGE_FILE = PROC_DIR / "ndvi_change.tif"
MASK_FILE = PROC_DIR / "ndvi_comparable_mask.tif"
NDVI_FILES = {"2019": PROC_DIR / "ndvi_2019.tif", "2026": PROC_DIR / "ndvi_2026.tif"}

OUT_TIF = PROC_DIR / "change_classes.tif"
OUT_PNG = OUT_DIR / "change_classes_map.png"
OUT_STATS = OUT_DIR / "change_class_statistics.csv"
OUT_SENS = OUT_DIR / "threshold_sensitivity.csv"

NAMES = {0: "Excluded (not comparable)",
         1: "Severe vegetation loss",
         2: "Moderate vegetation loss",
         3: "Relatively stable",
         4: "Moderate vegetation gain",
         5: "Strong vegetation gain"}
COLOURS = {0: "#202020", 1: "#b2182b", 2: "#ef8a62",
           3: "#f7f7f7", 4: "#67a9cf", 5: "#2166ac"}


# ------------------------------------------------------------- helpers
def read_float(path):
    """Read band 1 as float64; NoData / non-finite pixels become NaN."""
    with rasterio.open(path) as s:
        a = s.read(1).astype("float64")
        ok = s.read_masks(1) > 0          # False where the file says NoData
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
    """Area of one pixel from the affine transform (needs a metre CRS)."""
    with rasterio.open(path) as s:
        t, crs = s.transform, s.crs
    unit = str(getattr(crs, "linear_units", "")).lower() if crs else ""
    if crs is None or not crs.is_projected or ("metre" not in unit and "meter" not in unit):
        fatal(f"CRS {crs} is not projected in metres - areas would be wrong")
    return abs(t.a * t.e - t.b * t.d)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def verify_saved(path, expected, ref):
    """Read a saved GeoTIFF back and confirm grid and content are identical."""
    problems = compare_grids(ref, grid_of(path))
    with rasterio.open(path) as s:
        same = np.array_equal(s.read(1), expected)
        info = (f"dtype={s.dtypes[0]} nodata={s.nodata} "
                f"compress={s.profile.get('compress')}")
    status = "OK" if (not problems and same) else f"PROBLEM {problems} identical={same}"
    print(f"   {path.name}  {info}  [{status}]")
    if problems or not same:
        fatal(f"Saved file failed verification: {path}")


def classify(change, valid):
    """Return uint8 array of classes 0-5 (0 = excluded)."""
    cls = np.zeros(change.shape, dtype=np.uint8)
    c = np.where(valid, change, 0.0)      # avoids NaN comparisons
    cls[valid & (c <= SEVERE_LOSS)] = 1
    cls[valid & (c > SEVERE_LOSS) & (c <= MODERATE_LOSS)] = 2
    cls[valid & (c > MODERATE_LOSS) & (c < MODERATE_GAIN)] = 3
    cls[valid & (c >= MODERATE_GAIN) & (c < STRONG_GAIN)] = 4
    cls[valid & (c >= STRONG_GAIN)] = 5
    return cls


def rule_text(k):
    return {0: "comparable mask = 0 or NDVI change NoData",
            1: f"change <= {SEVERE_LOSS}",
            2: f"{SEVERE_LOSS} < change <= {MODERATE_LOSS}",
            3: f"{MODERATE_LOSS} < change < {MODERATE_GAIN}",
            4: f"{MODERATE_GAIN} <= change < {STRONG_GAIN}",
            5: f"change >= {STRONG_GAIN}"}[k]


# ---------------------------------------------------------------- main
def main():
    print("=" * 68)
    print("ForestWatch AI - Day 3: classify NDVI change")
    print("=" * 68)

    if not (SEVERE_LOSS < MODERATE_LOSS < MODERATE_GAIN < STRONG_GAIN):
        fatal("Thresholds must satisfy SEVERE_LOSS < MODERATE_LOSS < "
              "MODERATE_GAIN < STRONG_GAIN")

    # ---- 1. inputs and grid verification
    inputs = {"NDVI change": CHANGE_FILE, "comparable mask": MASK_FILE,
              "NDVI 2019": NDVI_FILES["2019"], "NDVI 2026": NDVI_FILES["2026"]}
    for name, p in inputs.items():
        if not p.exists():
            fatal(f"{name} not found: {p}\n   Run preprocess.py and calculate_ndvi.py first.")
    ref = grid_of(CHANGE_FILE)
    print(f"Reference grid (ndvi_change.tif): shape={ref['shape']} crs={ref['crs']}")
    print(f"   transform={tuple(ref['transform'])[:6]}")
    for name, p in inputs.items():
        probs = compare_grids(ref, grid_of(p))
        print(f"   {name:16s} {'grid OK' if not probs else 'MISMATCH: ' + '; '.join(probs)}")
        if probs:
            fatal(f"{name} is not aligned with the NDVI change raster")

    px = pixel_area_m2(CHANGE_FILE)
    print(f"Pixel area from affine transform: {px:.4f} m2")

    # ---- 2. validity
    change = read_float(CHANGE_FILE)
    comp = read_raw(MASK_FILE)
    odd = set(np.unique(comp).tolist()) - {0, 1}
    if odd:
        fatal(f"Comparable mask has unexpected values {sorted(odd)}")
    total = change.size
    comp_ok = comp == 1
    finite = np.isfinite(change)
    valid = comp_ok & finite
    print("\n### Validity")
    print(f"   total pixels                     {total:12,d}")
    print(f"   comparable mask = 1              {int(comp_ok.sum()):12,d} {pct(comp_ok.sum(), total)}")
    print(f"   change finite (not NoData)       {int(finite.sum()):12,d} {pct(finite.sum(), total)}")
    print(f"   comparable but change NoData     {int((comp_ok & ~finite).sum()):12,d}")
    print(f"   finite change but not comparable {int((~comp_ok & finite).sum()):12,d}")
    print(f"   VALID (used for classes 1-5)     {int(valid.sum()):12,d} {pct(valid.sum(), total)}")
    if (comp_ok & ~finite).any() or (~comp_ok & finite).any():
        print("   [WARN] mask and NoData disagree; only pixels satisfying BOTH are classified.")
    n_valid = int(valid.sum())
    if n_valid == 0:
        fatal("No valid pixels")

    # ---- 3. classify
    cls = classify(change, valid)
    counts = {k: int((cls == k).sum()) for k in range(6)}
    if sum(counts.values()) != total:
        fatal("Pixel accounting error: class counts do not add up to total")
    if int((cls[valid] == 0).sum()) != 0 or int((cls[~valid] != 0).sum()) != 0:
        fatal("Classification is not exclusive/exhaustive over valid pixels")

    print("\n### Class statistics (area from affine transform)")
    print(f"   {'class':34s}{'pixels':>11s}{'% all':>9s}{'% valid':>9s}{'ha':>12s}{'km2':>10s}")
    rows = []
    for k in range(6):
        n = counts[k]
        print(f"   {k} {NAMES[k]:32s}{n:11,d}{100 * n / total:8.2f}%"
              f"{(100 * n / n_valid if k else float('nan')):8.2f}%"
              f"{n * px / 1e4:12.2f}{n * px / 1e6:10.3f}")
        rows.append({"class_value": k, "class_name": NAMES[k], "rule": rule_text(k),
                     "pixels": n,
                     "percent_of_all_pixels": round(100 * n / total, 4),
                     "percent_of_valid_pixels": round(100 * n / n_valid, 4) if k else "",
                     "hectares": round(n * px / 1e4, 4),
                     "square_km": round(n * px / 1e6, 6)})
    print(f"   {'TOTAL':36s}{total:11,d}   (all classes sum to total: OK)")
    write_csv(OUT_STATS, rows)

    # ---- 4. threshold sensitivity
    print("\n### Threshold sensitivity: pixels with change <= threshold")
    cv = change[valid]
    base_n = int((cv <= min(SENSITIVITY_THRESHOLDS)).sum())
    srows = []
    print(f"   {'threshold':>9s}{'pixels':>11s}{'% valid':>9s}{'ha':>12s}{'km2':>10s}{'x strictest':>13s}")
    for t in SENSITIVITY_THRESHOLDS:
        n = int((cv <= t).sum())
        ratio = n / base_n if base_n else float("nan")
        print(f"   {t:9.2f}{n:11,d}{100 * n / n_valid:8.2f}%{n * px / 1e4:12.2f}"
              f"{n * px / 1e6:10.3f}{ratio:13.2f}")
        srows.append({"threshold": t, "pixels": n,
                      "percent_of_valid_pixels": round(100 * n / n_valid, 4),
                      "hectares": round(n * px / 1e4, 4),
                      "square_km": round(n * px / 1e6, 6),
                      "ratio_to_strictest_threshold": round(ratio, 3) if base_n else ""})
    write_csv(OUT_SENS, srows)
    print("   -> The loss area depends strongly on the (arbitrary) threshold.")

    # ---- 5. save raster, verify
    print("\n### Saving")
    save_geotiff(OUT_TIF, cls, CHANGE_FILE, nodata=0)     # class 0 = NoData
    verify_saved(OUT_TIF, cls, ref)
    print(f"   {OUT_STATS}\n   {OUT_SENS}")

    # ---- 6. map
    bd = ref["bounds"]
    extent = (bd[0], bd[2], bd[1], bd[3])
    cmap = ListedColormap([COLOURS[k] for k in range(6)])
    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.imshow(cls, cmap=cmap, vmin=-0.5, vmax=5.5, extent=extent, interpolation="nearest")
    ax.set_title("NDVI change classes 2019-08-29 to 2026-09-28\n"
                 "(NDVI change only - not confirmed land-cover change)")
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.tick_params(labelsize=7)
    handles = [Patch(color=COLOURS[k],
                     label=f"{k}: {NAMES[k]} ({100 * counts[k] / total:.2f}%)") for k in range(6)]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.07),
              ncol=2, fontsize=8)
    fig.tight_layout()
    OUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUT_PNG, dpi=130)
    plt.close(fig)
    print(f"   {OUT_PNG}")

    print("\n" + "=" * 68)
    print("LIMITATIONS:")
    print(" - NDVI change is not deforestation. Seasonality (30 days apart), haze,")
    print("   burns, crop cycles, regrowth and atmospheric differences all alter NDVI.")
    print(" - The mean change is positive, so 'gain' classes may reflect phenology or")
    print("   radiometric offset rather than real regrowth.")
    print(" - Thresholds are conventional starting points, not calibrated values.")
    print(" - Excluded (class 0) pixels may hide real change (clouds, shadows, etc.).")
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