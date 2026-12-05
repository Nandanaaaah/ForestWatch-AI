"""
ForestWatch AI - Data inspection script.

Finds Sentinel-2 files for each year, checks bands, values, NoData,
the scene classification map and geographic alignment, then saves a
side-by-side RGB comparison. Nothing is silently ignored: every problem
is printed and summarised at the end.

Run from the project root:  python scripts\\inspect_data.py
"""

import re
import sys
from pathlib import Path

import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")  # no GUI window needed
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- settings
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_FILE = ROOT / "outputs" / "day1_satellite_comparison.png"

YEARS = ["2019", "2026"]                 # sub-folders of data/raw
REQUIRED_BANDS = ["B02", "B03", "B04", "B08"]

# Values you gave me for the 2019 image (used only as a sanity check)
EXPECTED_SHAPE = (1103, 1470)            # (height, width)
EXPECTED_BOUNDS = (495078.215273, 8775317.843288, 509782.719088, 8786349.695109)
EXPECTED_CRS = "EPSG:32720"

# Official Sentinel-2 L2A Scene Classification (SCL) class names
SCL_NAMES = {
    0: "No data", 1: "Saturated/defective", 2: "Dark area pixels",
    3: "Cloud shadows", 4: "Vegetation", 5: "Not vegetated", 6: "Water",
    7: "Unclassified", 8: "Cloud medium prob.", 9: "Cloud high prob.",
    10: "Thin cirrus", 11: "Snow/ice",
}

errors = []     # serious problems (analysis would be wrong)
warnings = []   # things to be aware of


def err(msg):
    errors.append(msg)
    print(f"   [ERROR] {msg}")


def warn(msg):
    warnings.append(msg)
    print(f"   [WARN]  {msg}")


# ------------------------------------------------------- file discovery
def classify(path):
    """Guess what a file is from its name: B02/B03/..., TCI, SCL, dataMask."""
    n = path.name
    low = n.lower().replace(" ", "_")
    if "datamask" in low:
        return "dataMask"
    if "scene_class" in low or re.search(r"(?<![a-z0-9])scl(?![a-z0-9])", low):
        return "SCL"
    if "true_color" in low or "truecolor" in low:
        return "TCI"
    m = re.search(r"(?<![A-Za-z0-9])(B0[1-9]|B1[0-2]|B8A)(?![A-Za-z0-9])", n, re.I)
    return m.group(1).upper() if m else None


def discover(year):
    """Return ({key: path}, [unrecognised files], {dates found in names})."""
    folder = RAW_DIR / year
    found, unknown, dates = {}, [], set()
    if not folder.exists():
        return found, unknown, dates
    files = sorted(p for p in folder.rglob("*")
                   if p.is_file() and p.suffix.lower() in (".tif", ".tiff"))
    for p in files:
        dates.update(re.findall(r"\d{4}-\d{2}-\d{2}", p.name))
        key = classify(p)
        if key is None:
            unknown.append(p)
        elif key in found:
            warn(f"{year}: duplicate file for {key}; using {found[key].name}, "
                 f"ignoring {p.name}")
        else:
            found[key] = p
    return found, unknown, dates


# ------------------------------------------------------------ raster info
def get_meta(path):
    with rasterio.open(path) as s:
        return {
            "width": s.width, "height": s.height, "count": s.count,
            "dtypes": s.dtypes, "crs": s.crs, "bounds": s.bounds,
            "res": s.res, "nodata": s.nodata, "desc": s.descriptions,
        }


def print_meta(key, path, m):
    b = m["bounds"]
    print(f"   {key:8s} {path.name}")
    print(f"            size={m['width']}x{m['height']} (w x h)  bands={m['count']}  "
          f"dtype={set(m['dtypes'])}  nodata={m['nodata']}")
    print(f"            crs={m['crs']}  res=({m['res'][0]:.3f}, {m['res'][1]:.3f}) m")
    print(f"            bounds L={b.left:.3f} B={b.bottom:.3f} R={b.right:.3f} T={b.top:.3f}")
    if any(m["desc"]):
        print(f"            band descriptions={m['desc']}")


def valid_mask(arr, nodata):
    """True where a pixel holds real data (finite, not NoData, not zero)."""
    ok = np.isfinite(arr)
    if nodata is not None and np.isfinite(nodata):
        ok &= arr != nodata
    ok &= arr > 0   # Sentinel-2 L2A reflectance of exactly 0 means no data
    return ok


def band_scale(arr, valid):
    """Return divisor to convert values to 0-1 reflectance."""
    if valid.sum() == 0:
        return 1.0
    p99 = np.percentile(arr[valid], 99)
    return 1.0 if p99 <= 2.0 else 10000.0   # float 0-1, or integer DN x10000


def check_band(year, key, path, meta):
    """Read one band, print value/NoData statistics, return (array, valid)."""
    with rasterio.open(path) as s:
        arr = s.read(1).astype("float32")
        if s.count > 1:
            warn(f"{year} {key}: file has {s.count} bands; only band 1 is used "
                 f"(extra band may be a dataMask).")
    nan_n = int(np.isnan(arr).sum())
    nod_n = int((arr == meta["nodata"]).sum()) if meta["nodata"] is not None else 0
    zero_n = int((arr == 0).sum())
    valid = valid_mask(arr, meta["nodata"])
    vp = 100 * valid.mean()
    if valid.any():
        v = arr[valid]
        print(f"   {key}: NaN={nan_n} NoData={nod_n} zeros={zero_n} valid={vp:.2f}% | "
              f"min={v.min():.4g} p1={np.percentile(v, 1):.4g} "
              f"mean={v.mean():.4g} p99={np.percentile(v, 99):.4g} max={v.max():.4g}")
    else:
        err(f"{year} {key}: no valid pixels at all")
    if nan_n:
        warn(f"{year} {key}: {nan_n} NaN pixels")
    if vp < 99.0:
        warn(f"{year} {key}: only {vp:.2f}% valid pixels ({zero_n} zeros, "
             f"{nod_n} NoData) - treated as invalid")
    return arr, valid


# ------------------------------------------------------------ SCL check
def inspect_scl(year, path):
    print(f"\n   Scene classification map: {path.name}")
    with rasterio.open(path) as s:
        arr = s.read()
        dtype = s.dtypes[0]
    count = arr.shape[0]
    print(f"   bands={count} dtype={dtype}")

    if count == 1:
        vals, cnts = np.unique(arr[0], return_counts=True)
        print(f"   unique values: {vals.tolist()[:30]}")
        if vals.max() <= 11:
            total = cnts.sum()
            print("   VERDICT: RAW SCL class numbers (0-11) - usable for cloud masking.")
            for v, c in zip(vals, cnts):
                print(f"      class {v:2d} {SCL_NAMES.get(int(v), '?'):22s} {100*c/total:6.2f}%")
        else:
            warn(f"{year} SCL: single band but values exceed 11 - not standard SCL")
    else:
        # 3 or 4 bands = a coloured picture (RGB, maybe alpha)
        rgb = arr[:3].reshape(3, -1).T
        colours, cnts = np.unique(rgb, axis=0, return_counts=True)
        order = np.argsort(cnts)[::-1]
        print(f"   {len(colours)} distinct RGB colours. Top colours:")
        for i in order[:12]:
            print(f"      RGB{tuple(int(x) for x in colours[i])}  {100*cnts[i]/cnts.sum():6.2f}%")
        warn(f"{year} SCL is a VISUALISED RGB image, NOT raw class numbers. "
             f"Cannot be used directly as a cloud mask (needs palette matching "
             f"or a re-download of raw SCL).")


# ------------------------------------------------------ alignment check
def check_alignment(ma, mb, label_a, label_b):
    print(f"\n   Comparing {label_a} vs {label_b} (using B04)")
    if ma["crs"] != mb["crs"]:
        err(f"CRS differs: {ma['crs']} vs {mb['crs']}")
        return
    print(f"   CRS equal: {ma['crs']}")

    a, b = ma["bounds"], mb["bounds"]
    rx, ry = ma["res"]
    d = {"left": b.left - a.left, "bottom": b.bottom - a.bottom,
         "right": b.right - a.right, "top": b.top - a.top}
    for k, v in d.items():
        print(f"   {k:6s} offset = {v:+10.3f} m ({v / rx:+.2f} px)")

    # overlap
    ix = max(0, min(a.right, b.right) - max(a.left, b.left))
    iy = max(0, min(a.top, b.top) - max(a.bottom, b.bottom))
    overlap = 100 * ix * iy / ((a.right - a.left) * (a.top - a.bottom))
    print(f"   overlap = {overlap:.2f}% of {label_a} area")

    if (ma["width"], ma["height"]) != (mb["width"], mb["height"]):
        err(f"Image sizes differ: {ma['width']}x{ma['height']} vs "
            f"{mb['width']}x{mb['height']} - crop/resample needed before NDVI diff")
    if abs(ma["res"][0] - mb["res"][0]) > 1e-3 or abs(ma["res"][1] - mb["res"][1]) > 1e-3:
        err(f"Pixel size differs: {ma['res']} vs {mb['res']}")

    worst_px = max(abs(v) for v in d.values()) / rx
    if worst_px < 0.01:
        print("   ALIGNMENT: exact match.")
    elif worst_px < 1.0:
        warn(f"Sub-pixel shift (max {worst_px:.2f} px) - minor, acceptable for MVP")
    else:
        err(f"Images are shifted by up to {worst_px:.1f} px (~{worst_px*rx:.0f} m) - "
            f"crop both to the common window before change detection")


# ------------------------------------------------------------------ main
def main():
    print("=" * 66)
    print("ForestWatch AI - satellite data inspection")
    print("=" * 66)

    info = {}  # year -> dict with files, meta, arrays, valid mask

    for year in YEARS:
        print(f"\n### {year}  ({RAW_DIR / year})")
        files, unknown, dates = discover(year)
        if not files:
            err(f"{year}: no TIFF files found in {RAW_DIR / year}")
            continue

        print(f"   Recognised: {sorted(files)}")
        print(f"   Dates in filenames: {sorted(dates) or 'none found'}")
        if unknown:
            warn(f"{year}: unrecognised files: {[p.name for p in unknown]}")
        if dates and not any(d.startswith(year) for d in dates):
            warn(f"{year}: folder name does not match dates {sorted(dates)}")
        if len(dates) > 1:
            warn(f"{year}: several different dates in filenames: {sorted(dates)}")

        missing = [b for b in REQUIRED_BANDS if b not in files]
        if missing:
            err(f"{year}: missing required bands {missing}")
        else:
            print(f"   All required bands present: {REQUIRED_BANDS}")
        for opt in ("TCI", "SCL", "dataMask"):
            if opt not in files:
                print(f"   (optional) {opt} file not found")

        # metadata
        print("\n   --- Raster metadata ---")
        meta = {}
        for key, p in files.items():
            meta[key] = get_meta(p)
            print_meta(key, p, meta[key])

        # all bands in a year must share one grid
        ref = "B04" if "B04" in meta else next(iter(meta))
        for key, m in meta.items():
            if (m["width"], m["height"], m["crs"], m["bounds"]) != \
               (meta[ref]["width"], meta[ref]["height"], meta[ref]["crs"], meta[ref]["bounds"]):
                err(f"{year}: {key} grid differs from {ref} (size/CRS/bounds)")

        # pixel statistics for required bands
        print("\n   --- Reflectance / validity ---")
        arrays, valids, scales = {}, {}, {}
        for b in REQUIRED_BANDS:
            if b in files:
                arrays[b], valids[b] = check_band(year, b, files[b], meta[b])
                scales[b] = band_scale(arrays[b], valids[b])
        if scales:
            print(f"   Detected scale divisor(s): {sorted(set(scales.values()))} "
                  f"(10000 = integer DN, 1 = already 0-1 reflectance)")
            if len(set(scales.values())) > 1:
                warn(f"{year}: bands use different value scales {scales}")

        # combined mask: pixel valid in every required band
        combined = None
        if len(valids) == len(REQUIRED_BANDS) and \
           len({v.shape for v in valids.values()}) == 1:
            combined = np.logical_and.reduce(list(valids.values()))
            print(f"   Pixels valid in ALL 4 bands: {100*combined.mean():.2f}%")

        # dataMask
        if "dataMask" in files:
            with rasterio.open(files["dataMask"]) as s:
                dm = s.read(1)
            u = np.unique(dm).tolist()
            print(f"   dataMask values: {u}  (1 = valid data, 0 = no data)")
            print(f"   dataMask invalid pixels: {100*(dm == 0).mean():.2f}%")
            if combined is not None and dm.shape == combined.shape:
                mism = int(((dm > 0) != combined).sum())
                if mism:
                    warn(f"{year}: dataMask disagrees with band validity on {mism} pixels")
        else:
            warn(f"{year}: no dataMask file; validity inferred from NaN/NoData/zeros only")

        if "SCL" in files:
            inspect_scl(year, files["SCL"])
        else:
            warn(f"{year}: no scene classification file")

        info[year] = {"files": files, "meta": meta, "arrays": arrays,
                      "combined": combined, "scales": scales,
                      "dates": sorted(dates)}

    # ---- sanity check against values you supplied (2019 only)
    if "2019" in info and "B04" in info["2019"]["meta"]:
        print("\n### Check against your reported 2019 values")
        m = info["2019"]["meta"]["B04"]
        if (m["height"], m["width"]) != EXPECTED_SHAPE:
            warn(f"2019 size {m['height']}x{m['width']} != expected {EXPECTED_SHAPE}")
        if str(m["crs"]) != EXPECTED_CRS:
            warn(f"2019 CRS {m['crs']} != expected {EXPECTED_CRS}")
        b = m["bounds"]
        if max(abs(x - y) for x, y in zip((b.left, b.bottom, b.right, b.top),
                                          EXPECTED_BOUNDS)) > 1.0:
            warn("2019 bounds differ from the values you reported")
        else:
            print("   2019 size, CRS and bounds match your reported values.")

    # ---- alignment between years
    print("\n### Alignment between years")
    if all(y in info and "B04" in info[y]["meta"] for y in YEARS):
        check_alignment(info[YEARS[0]]["meta"]["B04"], info[YEARS[1]]["meta"]["B04"],
                        YEARS[0], YEARS[1])
        # compare brightness baselines (catches processing-baseline offsets)
        for b in ("B04",):
            p1 = []
            for y in YEARS:
                arr = info[y]["arrays"][b]
                v = arr[valid_mask(arr, info[y]["meta"][b]["nodata"])]
                p1.append(np.percentile(v, 1) / info[y]["scales"][b])
            print(f"   {b} 1st-percentile reflectance: {YEARS[0]}={p1[0]:.4f}, "
                  f"{YEARS[1]}={p1[1]:.4f}")
            if abs(p1[0] - p1[1]) > 0.08:
                warn(f"{b} baseline differs strongly between years (possible "
                     f"radiometric offset, e.g. processing baseline change)")
    else:
        err("Cannot check alignment: B04 missing for one or both years")

    # ---- RGB comparison image
    print("\n### RGB comparison")
    ready = [y for y in YEARS if y in info and
             all(b in info[y]["arrays"] for b in ("B04", "B03", "B02")) and
             len({info[y]["arrays"][b].shape for b in ("B04", "B03", "B02")}) == 1]
    if not ready:
        err("No year has a usable B04/B03/B02 set - image not created")
    else:
        # One shared stretch (2nd-98th percentile over BOTH years) so colours compare fairly
        pool = []
        for y in ready:
            for b in ("B04", "B03", "B02"):
                arr = info[y]["arrays"][b] / info[y]["scales"][b]
                v = arr[valid_mask(info[y]["arrays"][b], info[y]["meta"][b]["nodata"])]
                pool.append(v[::5])
        pool = np.concatenate(pool)
        lo, hi = np.percentile(pool, 2), np.percentile(pool, 98)
        print(f"   Shared colour stretch (reflectance): low={lo:.4f} high={hi:.4f}")

        fig, axes = plt.subplots(1, len(ready), figsize=(7 * len(ready), 6.5), squeeze=False)
        for ax, y in zip(axes[0], ready):
            a = info[y]["arrays"]
            sc = info[y]["scales"]
            rgb = np.dstack([a[b] / sc[b] for b in ("B04", "B03", "B02")])
            rgb = np.clip((rgb - lo) / (hi - lo), 0, 1)
            bad = ~valid_mask(a["B04"], info[y]["meta"]["B04"]["nodata"])
            rgb[bad] = 0  # invalid pixels shown black (counted in title)
            bd = info[y]["meta"]["B04"]["bounds"]
            ax.imshow(rgb, extent=(bd.left, bd.right, bd.bottom, bd.top))
            date = ", ".join(info[y]["dates"]) or y
            ax.set_title(f"{date}\ninvalid pixels (black): {100*bad.mean():.2f}%")
            ax.set_xlabel("Easting (m)")
            ax.set_ylabel("Northing (m)")
            ax.ticklabel_format(style="plain", useOffset=False)
            ax.tick_params(labelsize=7)
        fig.suptitle("ForestWatch AI - RGB (B04, B03, B02), shared colour scaling")
        fig.tight_layout()
        OUT_FILE.parent.mkdir(exist_ok=True)
        fig.savefig(OUT_FILE, dpi=150)
        plt.close(fig)
        print(f"   Saved: {OUT_FILE}")

    # ---- summary
    print("\n" + "=" * 66)
    print(f"SUMMARY: {len(errors)} error(s), {len(warnings)} warning(s)")
    for e in errors:
        print(f"  ERROR: {e}")
    for w in warnings:
        print(f"  WARN : {w}")
    print("=" * 66)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()