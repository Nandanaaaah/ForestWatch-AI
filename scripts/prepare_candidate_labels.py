"""
ForestWatch AI - Day 3, Script 3: preliminary WEAK labels (no training here).

  Class 1   = retained vegetation-loss candidate (from detect_hotspots.py)
  Class 0   = conservative stable-vegetation candidate:
              NDVI >= STABLE_NDVI_MIN in both years AND |change| <= STABLE_ABS_CHANGE_MAX
  Class 255 = unknown / uncertain / excluded. NEVER treat 255 as negative.

THESE ARE NOT GROUND TRUTH. They are produced by NDVI thresholds. A model
trained on them can only learn to imitate those threshold rules (plus
whatever noise they contain); it cannot be shown to detect real
deforestation unless it is validated against independent reference data
(e.g. manual interpretation of high-resolution imagery, or an independent
dataset such as PRODES or Global Forest Change) on locations NOT used in
training.

Run AFTER detect_hotspots.py:  python scripts\\prepare_candidate_labels.py
"""

import csv
import sys
import traceback

import numpy as np
import rasterio
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from common import (PROC_DIR, OUT_DIR, fatal, pct, grid_of, compare_grids,
                    save_geotiff)

# ------------------------------------------------------------ settings
STABLE_NDVI_MIN = 0.65          # NDVI needed in BOTH years for class 0
STABLE_ABS_CHANGE_MAX = 0.05    # |NDVI change| allowed for class 0
BUFFER_PIXELS = 0               # if > 0: drop class 0 within N px of any loss candidate
REQUIRE_SCL_VEG_BOTH_YEARS = False   # True: class 0 also needs SCL 4 in both years

FILES = {"NDVI 2019": PROC_DIR / "ndvi_2019.tif",
         "NDVI 2026": PROC_DIR / "ndvi_2026.tif",
         "NDVI change": PROC_DIR / "ndvi_change.tif",
         "comparable mask": PROC_DIR / "ndvi_comparable_mask.tif",
         "SCL 2019": PROC_DIR / "scl_2019.tif",
         "SCL 2026": PROC_DIR / "scl_2026.tif",
         "hotspots unfiltered": PROC_DIR / "hotspot_candidates_unfiltered.tif",
         "hotspots filtered": PROC_DIR / "hotspot_candidates_filtered.tif"}
CHANGE_FILE = FILES["NDVI change"]
OUT_TIF = PROC_DIR / "candidate_labels.tif"
OUT_CSV = OUT_DIR / "label_statistics.csv"
OUT_PNG = OUT_DIR / "candidate_labels_map.png"

REASONS = {1: "Excluded: not comparable / invalid",
           2: "Unknown: loss-candidate cluster removed by size filter",
           3: "Unknown: stable NDVI but SCL not vegetation (both years)",
           4: "Unknown: stable pixel inside buffer around loss candidate",
           5: "Unknown: valid, matches neither rule"}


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


# ---------------------------------------------------------------- main
def main():
    print("=" * 68)
    print("ForestWatch AI - Day 3: preliminary weak labels")
    print("=" * 68)
    print("WARNING: labels are threshold-generated, NOT verified ground truth.\n")

    # ---- 1. inputs and grid verification
    for name, p in FILES.items():
        if not p.exists():
            fatal(f"{name} not found: {p}\n   Run preprocess.py, calculate_ndvi.py "
                  f"and detect_hotspots.py first.")
    ref = grid_of(CHANGE_FILE)
    for name, p in FILES.items():
        probs = compare_grids(ref, grid_of(p))
        print(f"   {name:20s} {'grid OK' if not probs else 'MISMATCH: ' + '; '.join(probs)}")
        if probs:
            fatal(f"{name} is not aligned with the NDVI change raster")
    px = pixel_area_m2(CHANGE_FILE)

    # ---- 2. read
    n19, n26, ch = (read_float(FILES["NDVI 2019"]), read_float(FILES["NDVI 2026"]),
                    read_float(CHANGE_FILE))
    comp = read_raw(FILES["comparable mask"])
    scl19, scl26 = read_raw(FILES["SCL 2019"]), read_raw(FILES["SCL 2026"])
    unf_r, fil_r = read_raw(FILES["hotspots unfiltered"]), read_raw(FILES["hotspots filtered"])
    shape, total = ch.shape, ch.size

    valid = (comp == 1) & np.isfinite(n19) & np.isfinite(n26) & np.isfinite(ch)
    n_valid = int(valid.sum())
    if n_valid == 0:
        fatal("No valid pixels")
    unf = (unf_r == 1) & valid
    loss = (fil_r == 1) & valid
    print(f"\nValid pixels: {n_valid:,} of {total:,} ({pct(n_valid, total).strip()})")
    print(f"Loss candidates: unfiltered={int(unf.sum()):,}  retained (filtered)={int(loss.sum()):,}")
    if (fil_r == 1).sum() != loss.sum() or (loss & ~unf).any():
        print("   [WARN] hotspot masks disagree with the valid mask or each other")

    # ---- 3. stable candidates
    with np.errstate(invalid="ignore"):
        stable_ndvi = (valid & (n19 >= STABLE_NDVI_MIN) & (n26 >= STABLE_NDVI_MIN)
                       & (np.abs(ch) <= STABLE_ABS_CHANGE_MAX))
    scl_ok = (scl19 == 4) & (scl26 == 4) if REQUIRE_SCL_VEG_BOTH_YEARS \
        else np.ones(shape, bool)
    stable_scl = stable_ndvi & scl_ok
    removed_scl = stable_ndvi & ~scl_ok
    near = np.zeros(shape, bool)
    if BUFFER_PIXELS > 0:          # (iterations=0 would mean "repeat forever", so guard)
        near = ndimage.binary_dilation(unf, structure=np.ones((3, 3), bool),
                                       iterations=BUFFER_PIXELS)
    removed_buf = stable_scl & near
    overlap = int((stable_scl & loss).sum())
    stable = stable_scl & ~near & ~loss
    print(f"Stable rule: NDVI >= {STABLE_NDVI_MIN} both years, |change| <= "
          f"{STABLE_ABS_CHANGE_MAX}, SCL-both-years={REQUIRE_SCL_VEG_BOTH_YEARS}, "
          f"buffer={BUFFER_PIXELS}px")
    print(f"   stable by NDVI rule alone: {int(stable_ndvi.sum()):,}")
    print(f"   overlap stable/loss (must be 0): {overlap}")
    if overlap:
        print("   [WARN] overlap present; loss takes priority, overlapping pixels not class 0")

    # ---- 4. build labels
    labels = np.full(shape, 255, np.uint8)
    labels[stable] = 0
    labels[loss] = 1              # loss written last = priority

    # ---- 5. pixel accounting of class 255 (each pixel counted once)
    reason = np.zeros(shape, np.uint8)
    unlabelled = labels == 255
    reason[unlabelled & ~valid] = 1
    rest = unlabelled & valid
    reason[rest & unf] = 2
    rest = rest & ~unf
    reason[rest & removed_scl] = 3
    rest = rest & ~removed_scl
    reason[rest & removed_buf] = 4
    rest = rest & ~removed_buf
    reason[rest] = 5
    n0, n1, n255 = (int((labels == v).sum()) for v in (0, 1, 255))
    rc = {k: int((reason == k).sum()) for k in REASONS}
    if n0 + n1 + n255 != total or sum(rc.values()) != n255 or int((reason[labels != 255] > 0).sum()):
        fatal("Pixel accounting error")

    print("\n### Label statistics")
    print(f"   {'label':44s}{'pixels':>11s}{'% all':>9s}{'ha':>11s}")
    rows = []

    def add(value, name, n, in_valid):
        print(f"   {value!s:>4s} {name:39s}{n:11,d}{100 * n / total:8.2f}%{n * px / 1e4:11.2f}")
        rows.append({"label_value": value, "category": name, "pixels": n,
                     "percent_of_all_pixels": round(100 * n / total, 4),
                     "percent_of_valid_pixels": round(100 * n / n_valid, 4) if in_valid else "",
                     "hectares": round(n * px / 1e4, 4),
                     "square_km": round(n * px / 1e6, 6)})

    add(1, "Loss candidate (weak label)", n1, True)
    add(0, "Stable vegetation candidate (weak label)", n0, True)
    add(255, "Unknown / excluded - TOTAL", n255, False)
    for k, name in REASONS.items():
        add(255, "  " + name, rc[k], k != 1)
    print(f"   {'TOTAL':>4s} {'':39s}{total:11,d}   (accounting consistent: OK)")
    if n1:
        print(f"   class balance: {n0 / n1:.1f} stable pixels per loss pixel")
    else:
        print("   [WARN] no class-1 pixels: nothing to learn 'loss' from with these thresholds")
    print(f"   labelled pixels: {n0 + n1:,} ({100 * (n0 + n1) / total:.2f}% of raster); "
          f"the rest is NOT negative data.")

    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- 6. save raster and verify
    print("\n### Saving")
    save_geotiff(OUT_TIF, labels, CHANGE_FILE, nodata=255)
    verify_saved(OUT_TIF, labels, ref)
    print(f"   {OUT_CSV}")

    # ---- 7. figure
    bd = ref["bounds"]
    extent = (bd[0], bd[2], bd[1], bd[3])
    viz = np.where(labels == 255, 2, labels)
    cols = ["#2ca02c", "#d62728", "#bbbbbb"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1.3, 1]})
    a1.imshow(viz, cmap=ListedColormap(cols), vmin=-0.5, vmax=2.5, extent=extent,
              interpolation="nearest")
    a1.set_title("Weak candidate labels (NOT ground truth)")
    a1.ticklabel_format(style="plain", useOffset=False)
    a1.tick_params(labelsize=7)
    a1.legend(handles=[Patch(color=cols[0], label=f"0 stable candidate ({n0:,})"),
                       Patch(color=cols[1], label=f"1 loss candidate ({n1:,})"),
                       Patch(color=cols[2], label=f"255 unknown/excluded ({n255:,})")],
              loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=1, fontsize=8)
    names = ["class 0 stable", "class 1 loss"] + [REASONS[k].replace("Unknown: ", "")
                                                  .replace("Excluded: ", "") for k in REASONS]
    vals = [n0, n1] + [rc[k] for k in REASONS]
    pos = np.arange(len(vals))[::-1]
    a2.barh(pos, vals, color=[cols[0], cols[1]] + [cols[2]] * len(REASONS))
    a2.set_xscale("symlog", linthresh=1)
    a2.set_yticks(pos)
    a2.set_yticklabels(names, fontsize=7)
    for p_, v_ in zip(pos, vals):
        a2.text(max(v_, 1) * 1.1, p_, f"{v_:,}", va="center", fontsize=7)
    a2.set_xlim(0, max(max(vals), 10) * 30)
    a2.set_title("Pixel accounting (log scale)")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=130)
    plt.close(fig)
    print(f"   {OUT_PNG}")

    print("\n" + "=" * 68)
    print("READ BEFORE TRAINING ANYTHING:")
    print(" - Labels come from NDVI thresholds, not from observation. They are not")
    print("   verified ground truth.")
    print(" - A model trained on them mostly learns to reproduce these threshold")
    print("   rules; high accuracy against these labels says nothing about real")
    print("   deforestation. Independent validation (manual checks on high-resolution")
    print("   imagery or a reference dataset, on areas not used for training) is needed.")
    print(" - Class 255 is unknown, not 'no loss': mask it out of the training loss.")
    print(" - Class 0 only covers stable, very green pixels, so the model will not see")
    print("   hard negatives (pasture, crops, harvest, seasonal browning).")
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