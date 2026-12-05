"""
ForestWatch AI - Task 1: preprocessing and masks.

Decodes the coloured SCL maps into class numbers, checks every raster's
grid, builds valid masks (finite reflectance + SCL class 4 or 5), builds a
common mask for both years, saves GeoTIFFs and a comparison PNG.

Run from project root:  python scripts\\preprocess.py
"""

import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from common import (YEARS, REQUIRED, SCL_PALETTE, SCL_NAMES, SCL_KEEP,
                    SCL_UNKNOWN, RGB_TOL, PROC_DIR, OUT_DIR, fatal, pct,
                    require_files, grid_of, compare_grids, read_band,
                    finite_valid, decode_scl, save_geotiff)

WARNINGS = []


def warn(msg):
    WARNINGS.append(msg)
    print(f"   [WARN] {msg}")


def block_uniformity(c):
    """Share of aligned 2x2 pixel blocks holding one single SCL class.
    Close to 100% confirms SCL was 20 m data resampled to 10 m."""
    best = 0.0
    for r0 in (0, 1):
        for c0 in (0, 1):
            s = c[r0:, c0:]
            h, w = s.shape[0] // 2 * 2, s.shape[1] // 2 * 2
            b = s[:h, :w].reshape(h // 2, 2, w // 2, 2).transpose(0, 2, 1, 3)
            b = b.reshape(h // 2, w // 2, 4)
            best = max(best, float((b == b[..., :1]).all(axis=2).mean()))
    return best


def process_year(year, files):
    """Read bands, decode SCL, build masks for one year."""
    print(f"\n### {year}")
    # ---- spectral bands
    spec_ok = None
    all_zero = None
    for b in ("B02", "B03", "B04", "B08"):
        arr, dmask, info = read_band(files[b])
        fin = np.isfinite(arr)
        if not fin.any():
            fatal(f"{year} {b}: no finite values")
        nod = info["nodata"]
        n_nod = int((arr == nod).sum()) if nod is not None and np.isfinite(nod) else 0
        print(f"   {b}: dtype={info['dtype']} nodata={nod} flags={info['flags']}")
        print(f"        maskInvalid={int((~dmask).sum())} nonfinite={int((~fin).sum())} "
              f"==nodata={n_nod} zeros={int((arr == 0).sum())} "
              f"negative={int((arr < 0).sum())} >1.5={int((arr > 1.5).sum())} "
              f"min={arr[fin].min():.4f} max={arr[fin].max():.4f}")
        if info["dtype"] not in ("float32", "float64"):
            warn(f"{year} {b}: dtype {info['dtype']} - values may be scaled DN, not reflectance")
        if arr[fin].max() > 1.5:
            warn(f"{year} {b}: values above 1.5 present - check scaling/saturation")
        ok = finite_valid(arr, dmask, nod)
        spec_ok = ok if spec_ok is None else spec_ok & ok
        all_zero = (arr == 0) if all_zero is None else all_zero & (arr == 0)

    # ---- SCL
    classes, si = decode_scl(files["SCL"])
    print(f"\n   SCL: bands={si['bands']} dtype={si['dtype']} scale={si['scale']}")
    print(f"        max colour deviation of matched pixels = {si['max_dev']:.4f} "
          f"(tolerance {RGB_TOL})")
    if si["band4_values"] is not None:
        warn(f"{year} SCL has a 4th band (values {si['band4_values']}); it is ignored")
    total = classes.size
    vals, cnts = np.unique(classes, return_counts=True)
    for v, c in zip(vals, cnts):
        name = "UNKNOWN COLOUR" if v == SCL_UNKNOWN else SCL_NAMES[int(v)]
        print(f"        class {int(v):3d} {name:22s} {int(c):10,d} {pct(c, total)}")
    if si["unknown_top"]:
        warn(f"{year} SCL: {sum(c for _, c in si['unknown_top'])} pixels have colours "
             f"matching no class (excluded). Top: {si['unknown_top']}")
    print(f"        2x2-block uniformity (native-20 m check): "
          f"{100 * block_uniformity(classes):.2f}%")

    n_az = int(all_zero.sum())
    n_az0 = int((all_zero & (classes == 0)).sum())
    print(f"   Pixels with zero in all 4 bands: {n_az:,} "
          f"(of which SCL class 0 'No data': {n_az0:,})")
    if n_az != n_az0:
        warn(f"{year}: {n_az - n_az0:,} all-zero pixels are NOT SCL class 0 - inspect")

    # ---- masks
    keep = np.isin(classes, SCL_KEEP)
    valid = spec_ok & keep

    print("\n   Pixel accounting (each pixel counted once, in this order):")
    print(f"      total pixels                     {total:12,d}")
    n_spec = int((~spec_ok).sum())
    print(f"      excluded: invalid reflectance    {n_spec:12,d} {pct(n_spec, total)}")
    n_unk = int((spec_ok & (classes == SCL_UNKNOWN)).sum())
    print(f"      excluded: unknown SCL colour     {n_unk:12,d} {pct(n_unk, total)}")
    for code in range(12):
        if code in SCL_KEEP:
            continue
        n = int((spec_ok & (classes == code)).sum())
        if n:
            print(f"      excluded: SCL {code:2d} {SCL_NAMES[code]:18s}{n:12,d} {pct(n, total)}")
    n_valid = int(valid.sum())
    print(f"      RETAINED (SCL 4 or 5, valid)     {n_valid:12,d} {pct(n_valid, total)}")
    return {"classes": classes, "valid": valid}


def make_figure(data, labels, common):
    """2x3 PNG: decoded SCL, per-year masks, common mask, overlap categories."""
    lut = np.zeros((256, 3), np.uint8)
    for code, col in SCL_PALETTE.items():
        lut[code] = col
    lut[SCL_UNKNOWN] = (255, 0, 255)          # unknown colours shown magenta
    binary = ListedColormap(["#222222", "#2ca02c"])
    y1, y2 = YEARS

    fig, ax = plt.subplots(2, 3, figsize=(18, 10.5))
    for i, y in enumerate(YEARS):
        ax[0, i].imshow(lut[data[y]["classes"]], interpolation="nearest")
        ax[0, i].set_title(f"Decoded SCL {labels[y]}")
        v = data[y]["valid"]
        ax[1, i].imshow(v, cmap=binary, vmin=0, vmax=1, interpolation="nearest")
        ax[1, i].set_title(f"Valid mask {labels[y]} (green = kept, {100 * v.mean():.1f}%)")
    ax[0, 2].imshow(common, cmap=binary, vmin=0, vmax=1, interpolation="nearest")
    ax[0, 2].set_title(f"COMMON valid mask ({100 * common.mean():.1f}%)")
    cat = data[y1]["valid"].astype(int) + 2 * data[y2]["valid"].astype(int)
    cm = ListedColormap(["#222222", "#1f77b4", "#ff7f0e", "#2ca02c"])
    ax[1, 2].imshow(cat, cmap=cm, vmin=0, vmax=3, interpolation="nearest")
    ax[1, 2].set_title("Overlap of valid masks")
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])

    present = sorted({int(v) for y in YEARS for v in np.unique(data[y]["classes"])})
    h1 = [Patch(color=np.array(SCL_PALETTE.get(v, (255, 0, 255))) / 255,
                label=f"{v}: {SCL_NAMES.get(v, 'UNKNOWN')}") for v in present]
    h2 = [Patch(color="#1f77b4", label=f"valid {labels[y1]} only"),
          Patch(color="#ff7f0e", label=f"valid {labels[y2]} only"),
          Patch(color="#2ca02c", label="valid in both"),
          Patch(color="#222222", label="valid in neither")]
    fig.legend(handles=h1 + h2, loc="lower center", ncol=6, fontsize=9)
    fig.suptitle("ForestWatch AI - SCL decoding and valid masks (kept SCL classes: 4, 5)")
    fig.tight_layout(rect=[0, 0.07, 1, 0.96])
    out = OUT_DIR / "preprocess_mask_comparison.png"
    OUT_DIR.mkdir(exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main():
    print("=" * 68)
    print("ForestWatch AI - preprocessing")
    print("=" * 68)

    # ---- 1. discover files
    found, labels = {}, {}
    for y in YEARS:
        found[y], dates = require_files(y)
        labels[y] = dates[0] if dates else y
        print(f"{y}: dates in filenames {dates or 'none'}; files: "
              + ", ".join(f"{k}={found[y][k].name}" for k in REQUIRED))
        if len(dates) > 1:
            warn(f"{y}: several dates in filenames {dates}")

    # ---- 2. grid verification of every required raster
    ref_path = found[YEARS[0]]["B04"]
    ref = grid_of(ref_path)
    print(f"\n### Grid verification (reference = {YEARS[0]} B04)")
    print(f"   shape={ref['shape']} crs={ref['crs']}")
    print(f"   transform={tuple(ref['transform'])[:6]}")
    print(f"   bounds={ref['bounds']}")
    problems = []
    for y in YEARS:
        for k in REQUIRED:
            p = compare_grids(ref, grid_of(found[y][k]))
            print(f"   {y} {k:4s} {'OK' if not p else 'MISMATCH: ' + '; '.join(p)}")
            problems += [f"{y} {k}: {x}" for x in p]
    if problems:
        fatal("Grid mismatch - crop/resample before continuing:\n   " + "\n   ".join(problems))
    print("   All required rasters share one identical grid.")

    # ---- 3. per-year processing
    data = {y: process_year(y, found[y]) for y in YEARS}

    # ---- 4. common mask
    y1, y2 = YEARS
    v1, v2 = data[y1]["valid"], data[y2]["valid"]
    common = v1 & v2
    total = common.size
    print("\n### Common valid mask")
    print(f"   valid {y1}:            {int(v1.sum()):12,d} {pct(v1.sum(), total)}")
    print(f"   valid {y2}:            {int(v2.sum()):12,d} {pct(v2.sum(), total)}")
    print(f"   valid {y1} only:       {int((v1 & ~v2).sum()):12,d} {pct((v1 & ~v2).sum(), total)}")
    print(f"   valid {y2} only:       {int((~v1 & v2).sum()):12,d} {pct((~v1 & v2).sum(), total)}")
    print(f"   valid in neither:      {int((~v1 & ~v2).sum()):12,d} {pct((~v1 & ~v2).sum(), total)}")
    print(f"   COMMON (retained):     {int(common.sum()):12,d} {pct(common.sum(), total)}")
    print(f"   COMMON (excluded):     {int((~common).sum()):12,d} {pct((~common).sum(), total)}")

    a, b = data[y1]["classes"][common], data[y2]["classes"][common]
    print(f"\n   SCL transitions inside common mask (rows={y1}, cols={y2}):")
    print(f"                     {y2} veg(4)   {y2} not-veg(5)")
    for ca, name in ((4, "veg(4)"), (5, "not-veg(5)")):
        print(f"      {y1} {name:10s} {int(((a == ca) & (b == 4)).sum()):12,d} "
              f"{int(((a == ca) & (b == 5)).sum()):14,d}")
    print("   (Pixels that SCL labelled cloud/shadow/dark/unclassified in either year are"
          " dropped - this may hide some real change.)")

    # ---- 5. save GeoTIFFs
    print("\n### Saving GeoTIFFs")
    outputs = []
    for y in YEARS:
        outputs.append((PROC_DIR / f"scl_{y}.tif", data[y]["classes"], SCL_UNKNOWN))
        outputs.append((PROC_DIR / f"valid_mask_{y}.tif", data[y]["valid"].astype(np.uint8), None))
    outputs.append((PROC_DIR / "common_valid_mask.tif", common.astype(np.uint8), None))
    for path, arr, nod in outputs:
        save_geotiff(path, arr, ref_path, nodata=nod)
        back = compare_grids(ref, grid_of(path))          # read back and verify
        with rasterio.open(path) as s:
            same = np.array_equal(s.read(1), arr)
        status = "OK" if not back and same else f"PROBLEM {back} identical={same}"
        print(f"   {path.relative_to(PROC_DIR.parent.parent)}  [{status}]")
        if back or not same:
            fatal(f"Saved file failed verification: {path}")

    # ---- 6. figure
    print(f"\n### Figure\n   Saved: {make_figure(data, labels, common)}")

    # ---- summary
    print("\n" + "=" * 68)
    print(f"DONE. {len(WARNINGS)} warning(s).")
    for w in WARNINGS:
        print("  WARN:", w)
    print("Caveats: no dataMask files (validity relies on finite values + SCL);")
    print("SCL is 20 m data resampled to 10 m; SCL class 4 includes crops/pasture,")
    print("not only forest; class 5 includes bare soil, burnt and cleared land.")
    print("=" * 68)


if __name__ == "__main__":
    main()