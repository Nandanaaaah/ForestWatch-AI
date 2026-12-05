"""
ForestWatch AI - shared helpers used by preprocess.py and calculate_ndvi.py.
Handles file discovery, SCL colour decoding, grid checks and GeoTIFF saving.
"""

import re
import sys
from pathlib import Path

import numpy as np
import rasterio

# ------------------------------------------------------------- settings
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs"

YEARS = ["2019", "2026"]
REQUIRED = ["B02", "B03", "B04", "B08", "SCL"]

# Verified Sentinel Hub SCL visualisation palette (8-bit RGB)
SCL_PALETTE = {
    0: (0, 0, 0), 1: (255, 0, 0), 2: (47, 47, 47), 3: (100, 50, 0),
    4: (0, 160, 0), 5: (255, 230, 90), 6: (0, 0, 255), 7: (128, 128, 128),
    8: (192, 192, 192), 9: (255, 255, 255), 10: (100, 200, 255),
    11: (255, 150, 255),
}
SCL_NAMES = {
    0: "No data", 1: "Saturated/defective", 2: "Dark area pixels",
    3: "Cloud shadows", 4: "Vegetation", 5: "Not vegetated", 6: "Water",
    7: "Unclassified", 8: "Cloud medium prob.", 9: "Cloud high prob.",
    10: "Thin cirrus", 11: "Snow/ice",
}
SCL_KEEP = (4, 5)      # classes kept for terrestrial vegetation analysis
SCL_UNKNOWN = 255      # code we store for colours that match no class
RGB_TOL = 1.0          # allowed colour difference, in 8-bit levels (0-255)


# ------------------------------------------------------------- small utils
def fatal(msg):
    """Print a clear message and stop the script."""
    print(f"\n[FATAL] {msg}")
    sys.exit(1)


def pct(n, total):
    return f"{100 * n / total:6.2f}%" if total else "   n/a"


# ------------------------------------------------------- file discovery
def classify(path):
    """Guess file type from its name: B02/B03/B04/B08, SCL, TCI, dataMask."""
    low = path.name.lower().replace(" ", "_")
    if "datamask" in low:
        return "dataMask"
    if "scene_class" in low or re.search(r"(?<![a-z0-9])scl(?![a-z0-9])", low):
        return "SCL"
    if "true_color" in low or "truecolor" in low:
        return "TCI"
    m = re.search(r"(?<![A-Za-z0-9])(B0[1-9]|B1[0-2]|B8A)(?![A-Za-z0-9])",
                  path.name, re.I)
    return m.group(1).upper() if m else None


def discover(year):
    """Return ({type: path}, {dates found in filenames}) for one year folder."""
    folder = RAW_DIR / year
    files, dates = {}, set()
    if not folder.exists():
        fatal(f"Folder not found: {folder}")
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".tif", ".tiff"):
            dates.update(re.findall(r"\d{4}-\d{2}-\d{2}", p.name))
            key = classify(p)
            if key is None:
                print(f"   [WARN] {year}: unrecognised file ignored: {p.name}")
            elif key in files:
                print(f"   [WARN] {year}: duplicate {key}; keeping "
                      f"{files[key].name}, ignoring {p.name}")
            else:
                files[key] = p
    return files, dates


def require_files(year, needed=REQUIRED):
    files, dates = discover(year)
    missing = [k for k in needed if k not in files]
    if missing:
        fatal(f"{year}: missing {missing} in {RAW_DIR / year}")
    return files, sorted(dates)


# ------------------------------------------------------------ grid checks
def grid_of(path):
    with rasterio.open(path) as s:
        return {"shape": (s.height, s.width), "crs": s.crs,
                "transform": s.transform, "bounds": tuple(s.bounds)}


def compare_grids(ref, other):
    """Return a list of problems (empty list = identical grid)."""
    problems = []
    if ref["shape"] != other["shape"]:
        problems.append(f"shape {other['shape']} != {ref['shape']}")
    if ref["crs"] != other["crs"]:
        problems.append(f"CRS {other['crs']} != {ref['crs']}")
    if not np.allclose(tuple(ref["transform"])[:6], tuple(other["transform"])[:6],
                       rtol=0, atol=1e-6):
        problems.append("affine transform differs")
    if not np.allclose(ref["bounds"], other["bounds"], rtol=0, atol=1e-3):
        problems.append("bounds differ")
    return problems


# --------------------------------------------------------------- reading
def read_band(path):
    """Read band 1 as float32 plus the file's own validity mask."""
    with rasterio.open(path) as s:
        arr = s.read(1).astype("float32")
        dmask = s.read_masks(1) > 0            # False where file says "no data"
        info = {"nodata": s.nodata, "dtype": s.dtypes[0], "count": s.count,
                "flags": [f.name for f in s.mask_flag_enums[0]]}
    return arr, dmask, info


def finite_valid(arr, dmask, nodata):
    """True where value is finite, inside the file's mask and not == NoData.
    Zeros are NOT automatically invalid."""
    ok = np.isfinite(arr) & dmask
    if nodata is not None and np.isfinite(nodata):
        ok &= arr != nodata
    return ok


# ------------------------------------------------------------ SCL decode
def decode_scl(path, tol=RGB_TOL):
    """Turn the coloured SCL picture back into class numbers (0-11).
    Pixels whose colour matches no palette entry get code 255."""
    with rasterio.open(path) as s:
        data = s.read()
        dtype, count = s.dtypes[0], s.count
    if count < 3:
        fatal(f"SCL file has {count} band(s); expected an RGB image: {path.name}")

    rgb = data[:3].astype("float64")
    if np.issubdtype(np.dtype(dtype), np.floating):
        finite = np.isfinite(rgb)
        mx = rgb[finite].max() if finite.any() else 0.0
        if mx <= 1.0 + 1e-3:
            rgb *= 255.0
            scale = "float 0-1 -> x255"
        else:
            scale = "float already 0-255 (unexpected)"
    elif dtype == "uint8":
        scale = "uint8 0-255 (no scaling)"
    else:
        fatal(f"SCL dtype {dtype} not supported")

    classes = np.full(rgb.shape[1:], SCL_UNKNOWN, dtype=np.uint8)
    max_dev = 0.0
    for code, colour in SCL_PALETTE.items():
        # largest channel difference between each pixel and this class colour
        diff = np.abs(rgb - np.array(colour, float)[:, None, None]).max(axis=0)
        hit = diff <= tol
        if hit.any():
            max_dev = max(max_dev, float(diff[hit].max()))
        classes[hit] = code

    unknown = classes == SCL_UNKNOWN
    top = []
    if unknown.any():
        cols = np.round(np.nan_to_num(rgb[:, unknown], nan=-1)).T
        u, c = np.unique(cols, axis=0, return_counts=True)
        order = np.argsort(c)[::-1][:10]
        top = [(tuple(int(x) for x in u[i]), int(c[i])) for i in order]

    extra = None
    if count > 3:   # a 4th band is usually alpha; report it, never use it silently
        extra = np.unique(data[3])[:10].tolist()
    info = {"bands": count, "dtype": dtype, "scale": scale,
            "max_dev": max_dev, "unknown_top": top, "band4_values": extra}
    return classes, info


# ----------------------------------------------------------------- saving
def save_geotiff(path, arr, ref_path, nodata=None):
    """Save a 2-D array as a GeoTIFF with the same grid as ref_path."""
    with rasterio.open(ref_path) as ref:
        profile = {"driver": "GTiff", "height": ref.height, "width": ref.width,
                   "count": 1, "dtype": str(arr.dtype), "crs": ref.crs,
                   "transform": ref.transform, "nodata": nodata,
                   "compress": "deflate"}
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr, 1)