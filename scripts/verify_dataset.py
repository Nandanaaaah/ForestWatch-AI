"""
ForestWatch AI - Day 4, Script 2: independently verify the saved dataset.

Re-reads the saved arrays and compares them with the ORIGINAL rasters, so it
catches wrong channel order, leakage, mislabelled invalid pixels and
normalisation computed from the wrong data. Exits with code 1 if any
CRITICAL check fails. WARN = non-critical concern.

Run after prepare_dataset.py:  python scripts\\verify_dataset.py
"""

import csv
import hashlib
import json
import sys
import traceback

import numpy as np
import rasterio

from common import ROOT, YEARS, OUT_DIR, read_band, finite_valid

DATASET_DIR = ROOT / "data" / "dataset"
REPORT_FILE = OUT_DIR / "dataset_verification_report.txt"
BANDS = ["B02", "B03", "B04", "B08"]
EXPECTED_CHANNELS = [f"{y}_{b}" for y in YEARS for b in BANDS]
SPLITS = ["train", "val", "test"]
ARRAY_KINDS = ["images", "labels", "valid", "hotspot_ids"]
MANIFEST_COLS = ["patch_id", "split", "reason", "grid_row", "grid_col", "row_off",
                 "col_off", "patch_size", "index_in_split", "valid_pixels",
                 "padded_pixels", "positive_pixels", "negative_pixels",
                 "unknown_pixels", "n_hotspots", "hotspot_ids"]
CONFIG_KEYS = ["usable", "seed", "patch_size", "buffer_patches", "channel_names",
               "raster", "grid", "source_files", "layout", "split_summary",
               "class_weights", "limitations", "targets", "minimums"]


class Report:
    def __init__(self):
        self.lines, self.passes, self.crit, self.warn = [], 0, 0, 0

    def log(self, text=""):
        print(text)
        self.lines.append(text)

    def info(self, text):
        self.log(f"         {text}")

    def check(self, name, ok, detail="", critical=True):
        if ok:
            tag = "PASS"
            self.passes += 1
        elif critical:
            tag = "FAIL"
            self.crit += 1
        else:
            tag = "WARN"
            self.warn += 1
        self.log(f"[{tag}] {name}" + (f" - {detail}" if detail else ""))
        return ok


def pad_to(arr, Hp, Wp, fill, dtype):
    out = np.full((Hp, Wp), fill, dtype=dtype)
    h, w = min(arr.shape[0], Hp), min(arr.shape[1], Wp)
    out[:h, :w] = arr[:h, :w]
    return out


def compute_stats(imgs, val):
    C = imgs.shape[1]
    n, s = 0, np.zeros(C, np.float64)
    for i in range(imgs.shape[0]):
        m = val[i] == 1
        if m.any():
            x = np.asarray(imgs[i])[:, m].astype(np.float64)
            s += x.sum(axis=1)
            n += x.shape[1]
    mean = s / max(n, 1)
    ss = np.zeros(C, np.float64)
    for i in range(imgs.shape[0]):
        m = val[i] == 1
        if m.any():
            x = np.asarray(imgs[i])[:, m].astype(np.float64)
            ss += ((x - mean[:, None]) ** 2).sum(axis=1)
    return mean, np.sqrt(ss / max(n, 1)), n


# ------------------------------------------------------------- checks
def check_files(R, ctx):
    need = ["dataset_config.json", "normalization.json", "patch_manifest.csv"] + \
           [f"{s}_{k}.npy" for s in SPLITS for k in ARRAY_KINDS]
    missing = [n for n in need if not (DATASET_DIR / n).exists()]
    R.check("All dataset files exist", not missing, f"missing: {missing}" if missing else
            f"{len(need)} files found")
    return not missing


def load_context(R):
    ctx = {}
    with open(DATASET_DIR / "dataset_config.json", encoding="utf-8") as f:
        ctx["cfg"] = json.load(f)
    with open(DATASET_DIR / "normalization.json", encoding="utf-8") as f:
        ctx["norm"] = json.load(f)
    with open(DATASET_DIR / "patch_manifest.csv", newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        ctx["cols"] = rd.fieldnames
        ctx["rows"] = list(rd)
    ctx["S"] = {s: {k: np.load(DATASET_DIR / f"{s}_{k}.npy", mmap_mode="r")
                    for k in ARRAY_KINDS} for s in SPLITS}
    by = {s: [r for r in ctx["rows"] if r["split"] == s] for s in SPLITS}
    for s in SPLITS:
        by[s].sort(key=lambda r: int(r["index_in_split"]))
    ctx["by"] = by
    return ctx


def check_shapes(R, ctx):
    cfg, S, by = ctx["cfg"], ctx["S"], ctx["by"]
    ps, C = cfg["patch_size"], len(cfg["channel_names"])
    R.check("Channel order in config is 2019 B02,B03,B04,B08 then 2026 B02,B03,B04,B08",
            cfg["channel_names"] == EXPECTED_CHANNELS, str(cfg["channel_names"]))
    ok = True
    for s in SPLITS:
        n = S[s]["images"].shape[0]
        exp = {"images": ((n, C, ps, ps), np.float32), "labels": ((n, ps, ps), np.uint8),
               "valid": ((n, ps, ps), np.uint8), "hotspot_ids": ((n, ps, ps), np.int32)}
        for k, (shape, dt) in exp.items():
            a = S[s][k]
            good = a.shape == shape and a.dtype == dt
            ok &= good
            if not good:
                R.info(f"{s}_{k}: shape {a.shape} dtype {a.dtype}, expected {shape} {np.dtype(dt)}")
        ok &= (n == len(by[s]) == cfg["split_summary"][s]["patches"])
        R.info(f"{s}: {n} patches, images {S[s]['images'].shape} {S[s]['images'].dtype}")
    R.check("Array shapes, dtypes and patch counts match config and manifest", ok)


def check_label_values(R, ctx):
    bad = {}
    for s in SPLITS:
        lab = np.asarray(ctx["S"][s]["labels"])
        u = set(np.unique(lab).tolist())
        if not u <= {0, 1, 255}:
            bad[s] = sorted(u)
        R.info(f"{s}: label values present {sorted(u)}")
    R.check("Label values are only 0, 1, 255", not bad, str(bad) if bad else "")


def check_invalid_pixels(R, ctx):
    bad_lab = bad_img = bad_fin = bad_val = 0
    for s in SPLITS:
        S = ctx["S"][s]
        for i in range(S["images"].shape[0]):
            v = np.asarray(S["valid"][i])
            if not np.isin(v, (0, 1)).all():
                bad_val += 1
            inv = v == 0
            bad_lab += int((np.asarray(S["labels"][i])[inv] != 255).sum())
            img = np.asarray(S["images"][i])
            bad_img += int((img[:, inv] != 0).sum())
            bad_fin += int((~np.isfinite(img)).sum())
    R.check("No invalid input pixel carries a training label (valid==0 -> label 255)",
            bad_lab == 0, f"{bad_lab} violations")
    R.check("Invalid input pixels are zeroed in every channel", bad_img == 0, f"{bad_img} nonzero values")
    R.check("No NaN/inf anywhere in images", bad_fin == 0, f"{bad_fin} non-finite values")
    R.check("valid masks contain only 0/1", bad_val == 0)


def check_source_consistency(R, ctx):
    cfg, S, by = ctx["cfg"], ctx["S"], ctx["by"]
    ps = cfg["patch_size"]
    H, W = cfg["raster"]["height"], cfg["raster"]["width"]
    Hp, Wp = cfg["grid"]["padded_height"], cfg["grid"]["padded_width"]
    bands = cfg["source_files"]["bands"]
    names = cfg["channel_names"]
    valid_src = np.ones((H, W), bool)
    mism = {}
    for k, name in enumerate(names):
        arr, dm, info = read_band(ROOT / bands[name])
        valid_src &= finite_valid(arr, dm, info["nodata"])
        arr_p = pad_to(arr, Hp, Wp, 0.0, np.float32)
        n_bad = 0
        for s in SPLITS:
            for row in by[s]:
                i, r0, c0 = int(row["index_in_split"]), int(row["row_off"]), int(row["col_off"])
                v = np.asarray(S[s]["valid"][i]) == 1
                a = np.asarray(S[s]["images"][i, k])
                b = arr_p[r0:r0 + ps, c0:c0 + ps]
                if not np.array_equal(a[v], b[v]):
                    n_bad += 1
        mism[name] = n_bad
        del arr, arr_p
    R.check("Every saved channel equals its source band at the stated position "
            "(channel order verified against raw files)",
            all(v == 0 for v in mism.values()),
            f"mismatching patches per channel: {mism}" if any(mism.values()) else "")

    with rasterio.open(ROOT / "data" / "processed" / "ndvi_comparable_mask.tif") as src:
        comparable = (src.read(1) == 1) & (src.read_masks(1) > 0)

    valid_src &= comparable

    valid_p = pad_to(valid_src, Hp, Wp, False, bool)

    valid_p = pad_to(valid_src, Hp, Wp, False, bool)
    with rasterio.open(ROOT / cfg["source_files"]["labels"]) as s_:
        lab_p = pad_to(s_.read(1), Hp, Wp, 255, np.uint8)
    with rasterio.open(ROOT / cfg["source_files"]["hotspot_ids"]) as s_:
        ids_p = pad_to(s_.read(1).astype(np.int32), Hp, Wp, 0, np.int32)
    bad_val = bad_lab = bad_unk = bad_ids = 0
    for s in SPLITS:
        for row in by[s]:
            i, r0, c0 = int(row["index_in_split"]), int(row["row_off"]), int(row["col_off"])
            win = (slice(r0, r0 + ps), slice(c0, c0 + ps))
            v = valid_p[win]
            saved_v = np.asarray(S[s]["valid"][i]) == 1
            saved_l = np.asarray(S[s]["labels"][i])
            src_l = lab_p[win]
            bad_val += int(not np.array_equal(saved_v, v))
            bad_lab += int(not np.array_equal(saved_l, np.where(v, src_l, 255)))
            bad_unk += int((saved_l[src_l == 255] != 255).sum())
            bad_ids += int(not np.array_equal(np.asarray(S[s]["hotspot_ids"][i]),
                                              np.where(v, ids_p[win], 0)))
    R.check("Saved valid masks equal validity recomputed from raw bands", bad_val == 0,
            f"{bad_val} patches differ")
    R.check("Saved labels equal source labels (255 where input invalid)", bad_lab == 0,
            f"{bad_lab} patches differ")
    R.check("Unknown source labels remain 255 (never converted to negatives)", bad_unk == 0,
            f"{bad_unk} pixels changed")
    R.check("Saved hotspot IDs equal source hotspot_ids.tif", bad_ids == 0, f"{bad_ids} patches differ")


def check_spatial(R, ctx):
    cfg, by = ctx["cfg"], ctx["by"]
    ps, B = cfg["patch_size"], cfg["buffer_patches"]
    pxm = cfg["raster"].get("pixel_size_m", 10.0)
    items = [(s, int(r["grid_row"]), int(r["grid_col"]), int(r["row_off"]), int(r["col_off"]),
              r["patch_id"]) for s in SPLITS for r in by[s]]
    ids = [i[5] for i in items]
    pos = [(i[1], i[2]) for i in items]
    R.check("No duplicate patch IDs or grid positions",
            len(set(ids)) == len(ids) and len(set(pos)) == len(pos))
    Hp, Wp = cfg["grid"]["padded_height"], cfg["grid"]["padded_width"]
    inside = all(0 <= i[3] and i[3] + ps <= Hp and 0 <= i[4] and i[4] + ps <= Wp for i in items)
    R.check("All patch windows lie inside the (padded) grid", inside)
    overlap, min_gap, min_pix = 0, 10 ** 9, 10 ** 9
    for a in range(len(items)):
        for b in range(a + 1, len(items)):
            A, Bm = items[a], items[b]
            dy, dx = abs(A[3] - Bm[3]), abs(A[4] - Bm[4])
            if dy < ps and dx < ps:
                overlap += 1
            if A[0] != Bm[0]:
                min_gap = min(min_gap, max(abs(A[1] - Bm[1]), abs(A[2] - Bm[2])) - 1)
                min_pix = min(min_pix, max(max(dy - ps, 0), max(dx - ps, 0)))
    R.check("No pixel overlap between any two patches (all splits)", overlap == 0,
            f"{overlap} overlapping pairs")
    R.check(f"Different splits are separated by >= {B} empty patch(es)",
            min_gap >= B, f"minimum gap = {min_gap} patch(es)")
    R.info(f"minimum edge-to-edge distance between splits: {min_pix} px ~ {min_pix * pxm:.0f} m")


def check_duplicates(R, ctx):
    seen, cross, within = {}, 0, 0
    for s in SPLITS:
        imgs = ctx["S"][s]["images"]
        for i in range(imgs.shape[0]):
            h = hashlib.sha1(np.ascontiguousarray(imgs[i]).tobytes()).hexdigest()
            if h in seen:
                if seen[h] != s:
                    cross += 1
                else:
                    within += 1
            else:
                seen[h] = s
    R.check("No identical patch content across splits", cross == 0, f"{cross} duplicates")
    R.check("No identical patch content within a split", within == 0, f"{within} duplicates",
            critical=False)


def check_hotspots(R, ctx):
    cfg, S, by = ctx["cfg"], ctx["S"], ctx["by"]
    sets = {}
    untracked = 0
    for s in SPLITS:
        ids = np.asarray(S[s]["hotspot_ids"])
        lab = np.asarray(S[s]["labels"])
        u = np.unique(ids[ids > 0])
        sets[s] = set(u.tolist())
        untracked += int(((lab == 1) & (ids == 0)).sum())
        R.info(f"{s}: {len(u)} distinct hotspot IDs")
    shared = {f"{a}&{b}": sorted(sets[a] & sets[b])
              for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    R.check("No hotspot ID occurs in more than one split",
            all(not v for v in shared.values()),
            str({k: v for k, v in shared.items() if v}) if any(shared.values()) else "")
    R.check("Every positive pixel has a hotspot ID (leakage is trackable)", untracked == 0,
            f"{untracked} untracked positive pixels")
    man_ok = True
    for s in SPLITS:
        m = set()
        for r in by[s]:
            if r["hotspot_ids"]:
                m |= {int(x) for x in r["hotspot_ids"].split(";")}
        man_ok &= (m == sets[s]) and (sorted(sets[s]) == cfg["split_summary"][s]["hotspot_ids"])
    R.check("Manifest and config hotspot lists match the saved arrays", man_ok)


def check_normalization(R, ctx):
    norm, S = ctx["norm"], ctx["S"]
    R.check("normalization.json declares source_split = train", norm.get("source_split") == "train")
    R.check("normalization channel names match", norm.get("channel_names") == EXPECTED_CHANNELS)
    mean, std, n = compute_stats(S["train"]["images"], S["train"]["valid"])
    ok = (np.allclose(mean, norm["mean"], rtol=1e-6, atol=1e-9) and
          np.allclose(std, norm["std"], rtol=1e-6, atol=1e-9) and n == norm["n_valid_pixels"])
    R.check("Stored mean/std reproduce exactly from TRAIN arrays", ok,
            f"max |dmean|={np.abs(mean - np.array(norm['mean'])).max():.2e} "
            f"max |dstd|={np.abs(std - np.array(norm['std'])).max():.2e}")
    tot = sum(int((np.asarray(S[s]["valid"]) == 1).sum()) for s in SPLITS)
    other = tot - n
    if other > 0:
        R.check("Normalisation pixel count excludes val/test pixels",
                norm["n_valid_pixels"] < tot, f"used {n:,} of {tot:,} valid pixels")
    dm = []
    for s in ("val", "test"):
        if S[s]["images"].shape[0]:
            m2, _, _ = compute_stats(S[s]["images"], S[s]["valid"])
            dm.append(f"{s}: max|mean diff| vs train = {np.abs(m2 - mean).max():.4f}")
    for d in dm:
        R.info(d + "  (informational: differences are expected)")


def check_distributions(R, ctx):
    cfg, S, by = ctx["cfg"], ctx["S"], ctx["by"]
    ps = cfg["patch_size"]
    tot_valid = 0
    stats = {}
    for s in SPLITS:
        lab = np.asarray(S[s]["labels"])
        val = np.asarray(S[s]["valid"])
        pos, neg = int((lab == 1).sum()), int((lab == 0).sum())
        stats[s] = {"pos": pos, "neg": neg, "valid": int((val == 1).sum()),
                    "unk": lab.size - pos - neg}
        tot_valid += stats[s]["valid"]
        pp = np.array([(lab[i] == 1).sum() for i in range(lab.shape[0])])
        R.check(f"{s}: contains positive AND negative pixels", pos > 0 and neg > 0,
                f"pos={pos:,} neg={neg:,} pos%={100 * pos / max(pos + neg, 1):.2f}% "
                f"unknown={stats[s]['unk']:,}")
        if s != "train" and len(pp):
            R.check(f"{s}: not artificially balanced (some patches have no positives)",
                    bool((pp == 0).any()),
                    f"{int((pp == 0).sum())} of {len(pp)} patches without positives", critical=False)
        sm = cfg["split_summary"][s]
        R.check(f"{s}: class counts match config", sm["positive_pixels"] == pos and
                sm["negative_pixels"] == neg and sm["unknown_pixels"] == stats[s]["unk"])
    for s in SPLITS:
        share = stats[s]["valid"] / max(tot_valid, 1)
        R.check(f"{s}: area share {100 * share:.1f}% within 10 points of target "
                f"{100 * cfg['targets'][s]:.0f}%",
                abs(share - cfg["targets"][s]) <= 0.10, critical=False)
    tp, tn = stats["train"]["pos"], stats["train"]["neg"]
    pw = cfg["class_weights"]["positive_class_weight_neg_over_pos"]
    R.check("Recommended positive class weight = train neg/pos",
            tp > 0 and pw is not None and abs(pw - tn / tp) < 1e-6,
            f"stored={pw} recomputed={tn / tp if tp else 'n/a'}")
    R.check("Class weight declared as computed from train labels only",
            cfg["class_weights"].get("computed_from") == "train labels only")


def check_metadata(R, ctx):
    cfg, cols, rows = ctx["cfg"], ctx["cols"], ctx["rows"]
    missing = [k for k in CONFIG_KEYS if k not in cfg]
    R.check("dataset_config.json has all required keys", not missing, str(missing))
    R.check("Manifest has all required columns", cols == MANIFEST_COLS or
            all(c in cols for c in MANIFEST_COLS))
    R.check("Config says dataset is usable", bool(cfg.get("usable")),
            str(cfg.get("issues")))
    R.check("Config documents weak-label limitation", "weak" in cfg.get("limitations", "").lower())
    ps = cfg["patch_size"]
    ok = True
    for s in SPLITS:
        for r in ctx["by"][s]:
            i = int(r["index_in_split"])
            lab = np.asarray(ctx["S"][s]["labels"][i])
            val = np.asarray(ctx["S"][s]["valid"][i])
            ok &= (int(r["positive_pixels"]) == int((lab == 1).sum()) and
                   int(r["negative_pixels"]) == int((lab == 0).sum()) and
                   int(r["valid_pixels"]) == int((val == 1).sum()) and
                   int(r["unknown_pixels"]) == ps * ps - int((lab != 255).sum()))
        idx = [int(r["index_in_split"]) for r in ctx["by"][s]]
        ok &= idx == list(range(len(idx)))
    R.check("Manifest per-patch counts and indices match the saved arrays", ok)
    allowed = set(SPLITS) | {"buffer", "excluded"}
    R.check("Manifest split names are valid", all(r["split"] in allowed for r in rows))
    g = cfg["grid"]
    R.check("Manifest covers every grid cell once", len(rows) == g["rows"] * g["cols"],
            f"{len(rows)} rows vs {g['rows'] * g['cols']} cells")
    R.info(f"edge mode={g['edge_mode']} padded_pixels={g['padded_pixels']:,} "
           f"omitted_pixels={g['omitted_pixels']:,}")


# ---------------------------------------------------------------- main
def main():
    R = Report()
    R.log("=" * 70)
    R.log("ForestWatch AI - dataset verification")
    R.log("=" * 70)
    if not check_files(R, None):
        return R
    ctx = load_context(R)
    steps = [("Shapes, dtypes, channel order", check_shapes),
             ("Label values", check_label_values),
             ("Invalid-pixel handling", check_invalid_pixels),
             ("Consistency with original rasters", check_source_consistency),
             ("Spatial separation / overlap", check_spatial),
             ("Duplicate patches", check_duplicates),
             ("Hotspot leakage", check_hotspots),
             ("Normalisation is train-only", check_normalization),
             ("Class distributions", check_distributions),
             ("Metadata and manifest", check_metadata)]
    for title, fn in steps:
        R.log(f"\n--- {title} ---")
        try:
            fn(R, ctx)
        except Exception as exc:
            R.check(f"{title}: check crashed", False, f"{type(exc).__name__}: {exc}")
            traceback.print_exc()
    return R


if __name__ == "__main__":
    report = main()
    report.log("\n" + "=" * 70)
    report.log(f"RESULT: {report.passes} passed, {report.crit} CRITICAL failure(s), "
               f"{report.warn} warning(s)")
    report.log("Reminder: labels are weak heuristics; passing these checks proves the "
               "dataset is consistent and leak-free at patch/hotspot level, not that "
               "labels are correct or that a model will generalise.")
    report.log("=" * 70)
    OUT_DIR.mkdir(exist_ok=True)
    REPORT_FILE.write_text("\n".join(report.lines), encoding="utf-8")
    print(f"Report saved: {REPORT_FILE}")
    sys.exit(1 if report.crit else 0)