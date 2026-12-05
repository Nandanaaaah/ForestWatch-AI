"""
ForestWatch AI - Task 2: NDVI and NDVI change.

Needs the outputs of preprocess.py. NDVI = (B08 - B04) / (B08 + B04),
computed only where the common valid mask is true and the denominator is
positive. Saves float32 GeoTIFFs (NoData = -9999) and PNG maps.

Run from project root:  python scripts\\calculate_ndvi.py
"""

import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (YEARS, PROC_DIR, OUT_DIR, fatal, pct, require_files,
                    grid_of, compare_grids, read_band, finite_valid,
                    save_geotiff)

NODATA = -9999.0
NDVI_RANGE = (-0.2, 1.0)    # one fixed colour scale for both years


def ndvi_for_year(red, nir, ok):
    """Safe NDVI. Returns array (NaN where invalid) and a dict of removal counts."""
    c = {}
    finite = np.isfinite(red) & np.isfinite(nir)
    c["nonfinite"] = int((ok & ~finite).sum())
    ok = ok & finite
    denom = nir + red
    c["denom_zero"] = int((ok & (denom == 0)).sum())
    c["denom_negative"] = int((ok & (denom < 0)).sum())
    good = ok & (denom > 0)                      # only divide where safe
    ndvi = np.full(red.shape, np.nan, dtype=np.float32)
    with np.errstate(invalid="ignore"):
        np.divide(nir - red, denom, out=ndvi, where=good)
        out = good & ((ndvi < -1) | (ndvi > 1))   # impossible NDVI values
    c["out_of_range"] = int(out.sum())
    ndvi[out] = np.nan
    return ndvi, c


def stats_line(name, v):
    q = np.percentile(v, [1, 5, 25, 50, 75, 95, 99])
    print(f"   {name:13s} min={v.min():8.4f} max={v.max():8.4f} mean={v.mean():8.4f} "
          f"median={np.median(v):8.4f} std={v.std():7.4f}")
    print(f"   {'':13s} percentiles 1/5/25/50/75/95/99: "
          + " ".join(f"{x:7.4f}" for x in q))


def save_float(path, arr, ref_path):
    """Write float32 GeoTIFF, replacing NaN with the explicit NoData value."""
    out = np.where(np.isfinite(arr), arr, NODATA).astype("float32")
    save_geotiff(path, out, ref_path, nodata=NODATA)


def main():
    print("=" * 68)
    print("ForestWatch AI - NDVI and NDVI change")
    print("=" * 68)

    # ---- inputs
    found, labels = {}, {}
    for y in YEARS:
        found[y], dates = require_files(y, needed=["B04", "B08"])
        labels[y] = dates[0] if dates else y
    common_path = PROC_DIR / "common_valid_mask.tif"
    if not common_path.exists():
        fatal(f"{common_path} not found - run scripts\\preprocess.py first")

    ref_path = found[YEARS[0]]["B04"]
    ref = grid_of(ref_path)
    problems = []
    for name, path in [(f"{y} {k}", found[y][k]) for y in YEARS for k in ("B04", "B08")] \
            + [("common mask", common_path)]:
        problems += [f"{name}: {p}" for p in compare_grids(ref, grid_of(path))]
    if problems:
        fatal("Grid mismatch:\n   " + "\n   ".join(problems))
    print("Grid check OK (B04, B08 of both years and common mask are identical).")

    with rasterio.open(common_path) as s:
        common = s.read(1) == 1
    total = common.size
    print(f"Common valid mask: {int(common.sum()):,} of {total:,} pixels "
          f"({pct(common.sum(), total).strip()})")

    # ---- NDVI per year
    ndvi, counts = {}, {}
    for y in YEARS:
        red, dm_r, info_r = read_band(found[y]["B04"])
        nir, dm_n, info_n = read_band(found[y]["B08"])
        ok = common & finite_valid(red, dm_r, info_r["nodata"]) \
                    & finite_valid(nir, dm_n, info_n["nodata"])
        lost = int((common & ~ok).sum())
        ndvi[y], counts[y] = ndvi_for_year(red, nir, ok)
        counts[y]["mask_lost"] = lost
        print(f"\n{y} ({labels[y]}): removed after common mask -> "
              f"invalid band values={lost}, non-finite={counts[y]['nonfinite']}, "
              f"B04+B08==0: {counts[y]['denom_zero']}, B04+B08<0: {counts[y]['denom_negative']}, "
              f"NDVI outside [-1,1]: {counts[y]['out_of_range']}")

    # ---- final comparable mask (valid NDVI in BOTH years)
    y1, y2 = YEARS
    comparable = np.isfinite(ndvi[y1]) & np.isfinite(ndvi[y2])
    n_year = {y: int(np.isfinite(ndvi[y]).sum()) for y in YEARS}
    for y in YEARS:
        ndvi[y] = np.where(comparable, ndvi[y], np.nan).astype("float32")
    change = (ndvi[y2] - ndvi[y1]).astype("float32")
    change[~comparable] = np.nan
    if not comparable.any():
        fatal("No comparable pixels left")

    # ---- save rasters
    print("\n### Saving GeoTIFFs (float32, NoData = -9999)")
    save_float(PROC_DIR / f"ndvi_{y1}.tif", ndvi[y1], ref_path)
    save_float(PROC_DIR / f"ndvi_{y2}.tif", ndvi[y2], ref_path)
    save_float(PROC_DIR / "ndvi_change.tif", change, ref_path)
    save_geotiff(PROC_DIR / "ndvi_comparable_mask.tif", comparable.astype(np.uint8), ref_path)
    for name in (f"ndvi_{y1}.tif", f"ndvi_{y2}.tif", "ndvi_change.tif", "ndvi_comparable_mask.tif"):
        p = PROC_DIR / name
        bad = compare_grids(ref, grid_of(p))
        with rasterio.open(p) as s:
            print(f"   data/processed/{name}  dtype={s.dtypes[0]} nodata={s.nodata} "
                  f"grid={'OK' if not bad else bad}")
        if bad:
            fatal(f"Saved file has wrong grid: {name}")

    # ---- statistics
    print("\n### NDVI statistics (comparable pixels only)")
    stats_line(f"NDVI {y1}", ndvi[y1][comparable].astype("float64"))
    stats_line(f"NDVI {y2}", ndvi[y2][comparable].astype("float64"))
    stats_line("change", change[comparable].astype("float64"))

    # ---- area from the affine transform
    with rasterio.open(ref_path) as s:
        t, crs = s.transform, s.crs
    px_area = abs(t.a * t.e - t.b * t.d)         # m2 per pixel
    print("\n### Area (from affine transform)")
    unit = getattr(crs, "linear_units", "unknown")
    print(f"   CRS={crs} linear unit={unit} pixel size={abs(t.a):.4f} x {abs(t.e):.4f} "
          f"-> {px_area:.4f} m2/pixel")
    if not crs.is_projected or str(unit).lower() not in ("metre", "meter", "metres", "meters"):
        print("   [WARN] CRS is not projected in metres - areas below are NOT valid m2")

    def area_row(name, n):
        a = n * px_area
        print(f"   {name:34s} {n:10,d} px  {a / 1e6:9.3f} km2  {a / 1e4:11.1f} ha  "
              f"{pct(n, total)}")
    area_row("Whole raster", total)
    area_row("Common valid mask (preprocess)", int(common.sum()))
    area_row(f"Valid NDVI {y1}", n_year[y1])
    area_row(f"Valid NDVI {y2}", n_year[y2])
    area_row("COMPARABLE (both years)", int(comparable.sum()))
    print("   Note: this pixel-based total can differ slightly from an AOI polygon area"
          " quoted from GeoJSON; use the pixel-based figure for analysis.")

    # ---- figure 1: NDVI side by side
    OUT_DIR.mkdir(exist_ok=True)
    bd = ref["bounds"]
    extent = (bd[0], bd[2], bd[1], bd[3])
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#bbbbbb")                       # grey = excluded pixels
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), constrained_layout=True)
    for ax, y in zip(axes, YEARS):
        im = ax.imshow(np.ma.masked_invalid(ndvi[y]), cmap=cmap, vmin=NDVI_RANGE[0],
                       vmax=NDVI_RANGE[1], extent=extent, interpolation="nearest")
        ax.set_title(f"NDVI {labels[y]}")
        ax.ticklabel_format(style="plain", useOffset=False)
        ax.tick_params(labelsize=7)
    fig.colorbar(im, ax=axes, shrink=0.8, label="NDVI (same scale both maps)")
    fig.suptitle("ForestWatch AI - NDVI on comparable pixels (grey = excluded)")
    p1 = OUT_DIR / "ndvi_comparison.png"
    fig.savefig(p1, dpi=130)
    plt.close(fig)

    # ---- figure 2: change map + histogram
    vals = change[comparable]
    lim = max(0.1, float(np.ceil(np.percentile(np.abs(vals), 99) * 10) / 10))
    cm2 = plt.get_cmap("BrBG").copy()
    cm2.set_bad("#bbbbbb")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 6.5),
                                 gridspec_kw={"width_ratios": [1.4, 1]})
    im = a1.imshow(np.ma.masked_invalid(change), cmap=cm2, vmin=-lim, vmax=lim,
                   extent=extent, interpolation="nearest")
    a1.set_title(f"NDVI change ({labels[y2]}) - ({labels[y1]})\n"
                 f"negative = lower NDVI; NOT proof of deforestation")
    a1.ticklabel_format(style="plain", useOffset=False)
    a1.tick_params(labelsize=7)
    fig.colorbar(im, ax=a1, shrink=0.8, label="NDVI change")
    a2.hist(vals, bins=120, range=(-lim, lim), color="#5b8c85")
    a2.axvline(0, color="k", lw=1)
    a2.axvline(float(np.median(vals)), color="r", ls="--", lw=1,
               label=f"median {np.median(vals):.3f}")
    a2.set_xlabel("NDVI change")
    a2.set_ylabel("pixels")
    a2.set_title("Distribution of change (comparable pixels)")
    a2.legend()
    fig.tight_layout()
    p2 = OUT_DIR / "ndvi_change_map.png"
    fig.savefig(p2, dpi=130)
    plt.close(fig)
    print(f"\n### Figures\n   {p1}\n   {p2}")

    print("\n" + "=" * 68)
    print("CAVEATS (read before interpreting):")
    print(" - NDVI decrease is NOT proof of deforestation. Dry-season stress, a ~1-month")
    print("   seasonal offset (Aug 29 vs Sep 28), burn scars, smoke/haze, crop cycles and")
    print("   atmospheric-correction differences can all change NDVI.")
    print(" - SCL class 4 includes crops and pasture, not only forest.")
    print(" - SCL is 20 m resampled to 10 m; no dataMask files, so validity relies on")
    print("   finite values and SCL. Pixels SCL called cloud/shadow/dark are excluded.")
    print(" - Pixels lost to clouds/shadows/haze flags may hide real change.")
    print("=" * 68)


if __name__ == "__main__":
    main()