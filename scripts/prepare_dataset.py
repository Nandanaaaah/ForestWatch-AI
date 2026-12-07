"""
ForestWatch AI - Day 4, Script 1: build the deep-learning dataset.

Stacks 8 channels (2019 B02,B03,B04,B08 then 2026 B02,B03,B04,B08), cuts
non-overlapping patches, splits them SPATIALLY into train/val/test with
buffer zones, checks that no hotspot is shared between splits, computes
normalisation statistics from TRAINING data only and saves everything.

LABELS ARE WEAK (NDVI-threshold heuristics), NOT GROUND TRUTH.
  0 = stable-vegetation candidate, 1 = vegetation-loss candidate,
  255 = unknown/excluded (never a negative sample).
Spatial splitting reduces leakage but does NOT prove geographic
generalisation: this is one small region.

Split-layout selection uses only patch geometry and label/hotspot counts
(no model exists yet), so the test region is not chosen by performance.

Run from project root:  python scripts\\prepare_dataset.py
"""

import argparse
import csv
import itertools
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle

from common import (ROOT, YEARS, PROC_DIR, OUT_DIR, fatal, require_files,
                    grid_of, compare_grids, read_band, finite_valid)

# ------------------------------------------------------------ settings
BANDS = ["B02", "B03", "B04", "B08"]
CHANNEL_NAMES = [f"{y}_{b}" for y in YEARS for b in BANDS]   # exact channel order

PATCH_SIZE = 128
BUFFER_PATCHES = 1            # empty patches between regions
EDGE_MODE = "pad"             # "pad" or "drop"
SEED = 42

MIN_VALID_FRACTION = 0.50     # patch needs >= 50% valid input pixels
MIN_LABELLED_FRACTION = 0.02  # ...and >= 2% pixels labelled 0 or 1

TARGET = {1: 0.70, 2: 0.15, 3: 0.15}          # train / val / test
SPLIT = {1: "train", 2: "val", 3: "test"}
MIN_POS_PIXELS = 500          # per split (positive = label 1)
MIN_NEG_PIXELS = 5000         # per split (negative = label 0)
MIN_HOTSPOTS = 5              # per split

DATASET_DIR = ROOT / "data" / "dataset"
LABEL_FILE = PROC_DIR / "candidate_labels.tif"
HOTSPOT_FILE = PROC_DIR / "hotspot_ids.tif"
OPTIONAL_ALIGN = {"ndvi_comparable_mask": PROC_DIR / "ndvi_comparable_mask.tif",
                  "common_valid_mask": PROC_DIR / "common_valid_mask.tif"}

# Values you reported (warning-only sanity check, never used in computation)
REPORTED_LABEL_COUNTS = {0: 934105, 1: 13734, 255: 673571}

MANIFEST_FIELDS = ["patch_id", "split", "reason", "grid_row", "grid_col",
                   "row_off", "col_off", "patch_size", "index_in_split",
                   "valid_pixels", "padded_pixels", "positive_pixels",
                   "negative_pixels", "unknown_pixels", "n_hotspots", "hotspot_ids"]

LIMITATIONS = ("Weak heuristic labels (NDVI thresholds), not verified ground truth. "
               "Single small region and two dates. Spatial splitting reduces leakage "
               "but does not establish geographic generalisation. A model trained on "
               "this data learns a proxy for vegetation loss, not confirmed deforestation. "
               "Label 255 is unknown, not negative.")


def section(title):
    print(f"\n### {title}")


def jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return o.as_posix()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def parse_args():
    p = argparse.ArgumentParser(description="Build ForestWatch AI patch dataset")
    p.add_argument("--patch-size", type=int, default=PATCH_SIZE)
    p.add_argument("--buffer-patches", type=int, default=BUFFER_PATCHES)
    p.add_argument("--edge-mode", choices=("pad", "drop"), default=EDGE_MODE)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--allow-incomplete", action="store_true",
                   help="save even if a split fails the minimum-content rules "
                        "(config is then marked usable=false)")
    return p.parse_args()


# ------------------------------------------------- discovery / validation
def discover_inputs():
    band_paths, dates = [], {}
    for y in YEARS:
        files, d = require_files(y, needed=BANDS)     # fatal if a band is missing
        dates[y] = d
        for b in BANDS:
            band_paths.append((f"{y}_{b}", files[b]))
    return band_paths, dates


def validate_grids(band_paths):
    extra = []
    for name, p in (("candidate_labels", LABEL_FILE), ("hotspot_ids", HOTSPOT_FILE)):
        if not p.exists():
            fatal(f"{p} not found - run the Day 3 scripts first")
        extra.append((name, p))
    for name, p in OPTIONAL_ALIGN.items():
        if p.exists():
            extra.append((name, p))
        else:
            print(f"   [WARN] optional file missing (not used): {p.name}")
    ref = grid_of(band_paths[0][1])
    print(f"   reference: shape={ref['shape']} crs={ref['crs']}")
    print(f"   transform={tuple(ref['transform'])[:6]}")
    print(f"   bounds={ref['bounds']}")
    bad = []
    for name, p in band_paths + extra:
        probs = compare_grids(ref, grid_of(p))
        print(f"   {name:22s} {'grid OK' if not probs else 'MISMATCH: ' + '; '.join(probs)}")
        bad += [f"{name}: {x}" for x in probs]
    if bad:
        fatal("Grid mismatch:\n   " + "\n   ".join(bad))
    with rasterio.open(band_paths[0][1]) as s:
        res = s.res
    print(f"   pixel size = {res[0]:.3f} x {res[1]:.3f} m")
    if not (9.0 <= res[0] <= 11.0):
        print("   [WARN] pixel size is not close to 10 m")
    return ref, extra


def grid_dims(H, W, ps, mode):
    if mode == "pad":
        return -(-H // ps), -(-W // ps)
    return H // ps, W // ps


# ------------------------------------------------------------- loading
def load_arrays(band_paths, H, W, Hp, Wp):
    """Return stack (8,Hp,Wp) float32, valid (Hp,Wp) bool, labels uint8, ids int32."""
    h, w = min(H, Hp), min(W, Wp)
    stack = np.zeros((len(band_paths), Hp, Wp), dtype=np.float32)
    valid_full = np.ones((H, W), dtype=bool)

    section("Band validation (zeros are NOT assumed invalid)")
    for i, (name, path) in enumerate(band_paths):
        arr, dmask, info = read_band(path)
        if arr.shape != (H, W):
            fatal(f"{name}: shape {arr.shape} != {(H, W)}")
        ok = finite_valid(arr, dmask, info["nodata"])
        fin = np.isfinite(arr)
        if not ok.any():
            fatal(f"{name}: no valid pixels")
        nod = info["nodata"]
        n_nod = int((arr == nod).sum()) if nod is not None and np.isfinite(nod) else 0
        v = arr[ok]
        print(f"   {name:10s} dtype={info['dtype']} nodata={nod} flags={info['flags']}")
        print(f"              nonfinite={int((~fin).sum())} maskInvalid={int((~dmask).sum())} "
              f"==nodata={n_nod} negative={int((v < 0).sum())} >1.5={int((v > 1.5).sum())} "
              f"valid={100 * ok.mean():.3f}% min={v.min():.4f} max={v.max():.4f}")
        if info["dtype"] not in ("float32", "float64"):
            print(f"   [WARN] {name}: dtype {info['dtype']} - reflectance scaling unverified")
        stack[i, :h, :w] = np.where(ok, arr, 0.0)[:h, :w]
        valid_full &= ok
        del arr, dmask, ok, fin, v

    with rasterio.open(PROC_DIR / "ndvi_comparable_mask.tif") as src:
        comparable = (src.read(1) == 1) & (src.read_masks(1) > 0)

    valid_full &= comparable

    valid = np.zeros((Hp, Wp), dtype=bool)
    valid[:h, :w] = valid_full[:h, :w]
    stack[:, ~valid] = 0.0

    valid = np.zeros((Hp, Wp), dtype=bool)
    valid[:h, :w] = valid_full[:h, :w]
    stack[:, ~valid] = 0.0          # invalid in ANY band -> zero in ALL channels

    with rasterio.open(LABEL_FILE) as s:
        lab_src = s.read(1)
        lab_nodata = s.nodata
    with rasterio.open(HOTSPOT_FILE) as s:
        ids_src = s.read(1).astype(np.int32)

    section("Label validation")
    vals, cnts = np.unique(lab_src, return_counts=True)
    print(f"   candidate_labels values: {dict(zip(vals.tolist(), cnts.tolist()))} nodata={lab_nodata}")
    if not set(vals.tolist()) <= {0, 1, 255}:
        fatal(f"Unexpected label values {vals.tolist()} (expected only 0, 1, 255)")
    if lab_nodata != 255:
        print(f"   [WARN] label NoData metadata is {lab_nodata}, expected 255")
    for k, expected in REPORTED_LABEL_COUNTS.items():
        got = int((lab_src == k).sum())
        if got != expected:
            print(f"   [WARN] class {k}: file has {got:,} but you reported {expected:,}")
    if ids_src.min() < 0:
        fatal("hotspot_ids.tif contains negative IDs")

    invalid_labelled = int(((lab_src != 255) & ~valid_full).sum())
    print(f"   labelled (0/1) pixels with INVALID input -> forced to 255: {invalid_labelled:,}")
    lab_final = lab_src.copy()
    lab_final[~valid_full] = 255
    ids_final = np.where(valid_full, ids_src, 0).astype(np.int32)

    labels = np.full((Hp, Wp), 255, dtype=np.uint8)
    ids = np.zeros((Hp, Wp), dtype=np.int32)
    labels[:h, :w] = lab_final[:h, :w]
    ids[:h, :w] = ids_final[:h, :w]

    pos_total = int((lab_final == 1).sum())
    pos_in = int((labels == 1).sum())
    untracked = int(((labels == 1) & (ids == 0)).sum())
    print(f"   positives in source: {pos_total:,}; inside gridded area: {pos_in:,}")
    print(f"   hotspot IDs in gridded area: {len(np.unique(ids[ids > 0]))}")
    if untracked:
        fatal(f"{untracked:,} positive pixels have no hotspot ID, so hotspot leakage "
              f"cannot be checked. Re-run detect_hotspots.py and prepare_candidate_labels.py.")
    n_id_not_pos = int(((ids > 0) & (labels != 1)).sum())
    if n_id_not_pos:
        print(f"   [INFO] {n_id_not_pos:,} hotspot-ID pixels are not label 1 (e.g. invalid input)")

    info = {"invalid_labelled": invalid_labelled, "positives_source": pos_total,
            "positives_gridded": pos_in,
            "valid_fraction_image": float(valid_full.mean())}
    return stack, valid, labels, ids, info


# ----------------------------------------------------------- patch cells
def build_cells(labels, valid, ids, H, W, ps, nr, nc):
    cells = {}
    min_valid = MIN_VALID_FRACTION * ps * ps
    min_lab = MIN_LABELLED_FRACTION * ps * ps
    for r in range(nr):
        for c in range(nc):
            r0, c0 = r * ps, c * ps
            sl = (slice(r0, r0 + ps), slice(c0, c0 + ps))
            lab = labels[sl]
            real = max(0, min(H, r0 + ps) - r0) * max(0, min(W, c0 + ps) - c0)
            idw = ids[sl]
            u, cnt = np.unique(idw[idw > 0], return_counts=True)
            cell = {"r0": r0, "c0": c0, "valid": int(valid[sl].sum()),
                    "pos": int((lab == 1).sum()), "neg": int((lab == 0).sum()),
                    "padded": int(ps * ps - real),
                    "hot": dict(zip(u.tolist(), cnt.tolist()))}
            if cell["valid"] < min_valid:
                cell["ineligible"] = "mostly padding/invalid input"
            elif cell["pos"] + cell["neg"] < min_lab:
                cell["ineligible"] = "too few labelled pixels"
            else:
                cell["ineligible"] = ""
            cells[(r, c)] = cell
    return cells


# ---------------------------------------------------------- split search
def enumerate_layouts(nr, nc, B):
    for orient, n in (("cols", nc), ("rows", nr)):
        total = n - 2 * B
        if total < 3:
            continue
        for roles in itertools.permutations((1, 2, 3)):
            for s1 in range(1, total - 1):
                for s2 in range(1, total - s1):
                    yield orient, roles, (s1, s2, total - s1 - s2)


def make_assignment(orient, roles, sizes, B, nr, nc):
    n = nc if orient == "cols" else nr
    line = np.full(n, -1, dtype=np.int16)            # -1 = buffer
    pos = 0
    for k, (role, size) in enumerate(zip(roles, sizes)):
        line[pos:pos + size] = role
        pos += size + (B if k < 2 else 0)
    if orient == "cols":
        return np.tile(line[None, :], (nr, 1))
    return np.tile(line[:, None], (1, nc))


def resolve_shared_hotspots(assign, hs):
    """Remove patches so each hotspot lives in exactly one split."""
    removed = 0
    while True:
        changed = False
        for lst in hs.values():
            per = {}
            for (r, c), n in lst:
                s = int(assign[r, c])
                if s > 0:
                    per[s] = per.get(s, 0) + n
            if len(per) > 1:
                owner = sorted(per.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
                for (r, c), _ in lst:
                    if assign[r, c] > 0 and assign[r, c] != owner:
                        assign[r, c] = -3
                        removed += 1
                        changed = True
        if not changed:
            return removed


def evaluate(assign0, E, V, P, N, hs, eligible_valid):
    assign = assign0.copy()
    assign[(assign > 0) & ~E] = -2
    removed = resolve_shared_hotspots(assign, hs)
    st = {}
    for s in (1, 2, 3):
        m = assign == s
        st[s] = {"patches": int(m.sum()), "valid": int(V[m].sum()),
                 "pos": int(P[m].sum()), "neg": int(N[m].sum()),
                 "hotspots": sum(1 for lst in hs.values()
                                 if any(assign[r, c] == s for (r, c), _ in lst))}
    viol = []
    for s, d in st.items():
        nm = SPLIT[s]
        if d["patches"] == 0:
            viol.append(f"{nm}: no patches")
            continue
        if d["pos"] < MIN_POS_PIXELS:
            viol.append(f"{nm}: {d['pos']} positive pixels (< {MIN_POS_PIXELS})")
        if d["neg"] < MIN_NEG_PIXELS:
            viol.append(f"{nm}: {d['neg']} negative pixels (< {MIN_NEG_PIXELS})")
        if d["hotspots"] < MIN_HOTSPOTS:
            viol.append(f"{nm}: {d['hotspots']} hotspots (< {MIN_HOTSPOTS})")
    kept_valid = sum(d["valid"] for d in st.values())
    kept_pos = sum(d["pos"] for d in st.values())
    if kept_valid == 0:
        score = float("inf")
    else:
        area_dev = sum(abs(st[s]["valid"] / kept_valid - TARGET[s]) for s in st)
        pos_dev = (sum(abs(st[s]["pos"] / kept_pos - TARGET[s]) for s in (2, 3))
                   if kept_pos else 1.0)
        lost = 1.0 - kept_valid / max(eligible_valid, 1)
        score = area_dev + 0.5 * pos_dev + 0.25 * lost
    return {"assign": assign, "stats": st, "violations": viol,
            "score": score, "removed_shared": removed}


# -------------------------------------------------------------- writing
def write_split(name, cell_list, stack, labels, valid, ids, ps):
    n, C = len(cell_list), stack.shape[0]
    paths = {k: DATASET_DIR / f"{name}_{k}.npy"
             for k in ("images", "labels", "valid", "hotspot_ids")}
    shapes = {"images": ((n, C, ps, ps), np.float32), "labels": ((n, ps, ps), np.uint8),
              "valid": ((n, ps, ps), np.uint8), "hotspot_ids": ((n, ps, ps), np.int32)}
    if n == 0:
        for k, p in paths.items():
            np.save(p, np.zeros(shapes[k][0], dtype=shapes[k][1]))
        return
    mm = {k: np.lib.format.open_memmap(paths[k], mode="w+", dtype=shapes[k][1],
                                       shape=shapes[k][0]) for k in paths}
    for i, (r, c) in enumerate(cell_list):
        sl = (slice(r * ps, (r + 1) * ps), slice(c * ps, (c + 1) * ps))
        mm["images"][i] = stack[:, sl[0], sl[1]]
        mm["labels"][i] = labels[sl]
        mm["valid"][i] = valid[sl].astype(np.uint8)
        mm["hotspot_ids"][i] = ids[sl]
    for m in mm.values():
        m.flush()


def compute_normalization():
    """Per-channel mean/std over valid pixels of the saved TRAIN patches only."""
    imgs = np.load(DATASET_DIR / "train_images.npy", mmap_mode="r")
    val = np.load(DATASET_DIR / "train_valid.npy", mmap_mode="r")
    C = imgs.shape[1]
    n, s = 0, np.zeros(C, dtype=np.float64)
    for i in range(imgs.shape[0]):
        m = val[i] == 1
        if m.any():
            x = np.asarray(imgs[i])[:, m].astype(np.float64)
            s += x.sum(axis=1)
            n += x.shape[1]
    if n == 0:
        fatal("No valid training pixels - cannot compute normalisation")
    mean = s / n
    ss = np.zeros(C, dtype=np.float64)
    for i in range(imgs.shape[0]):
        m = val[i] == 1
        if m.any():
            x = np.asarray(imgs[i])[:, m].astype(np.float64)
            ss += ((x - mean[:, None]) ** 2).sum(axis=1)
    std = np.sqrt(ss / n)
    if (std < 1e-8).any():
        fatal(f"Near-zero std in some channel: {std}")
    return mean, std, n, imgs.shape[0]


# ------------------------------------------------------------- figures
def plot_split_map(labels, assign, cells, ps, H, W, path):
    img = np.zeros(labels.shape + (3,), dtype=np.float32)
    img[labels == 0] = (0.80, 0.92, 0.80)
    img[labels == 1] = (0.85, 0.10, 0.10)
    img[labels == 255] = (0.93, 0.93, 0.93)
    colours = {1: "#1b9e77", 2: "#377eb8", 3: "#ff7f00",
               -1: "#444444", -2: "#999999", -3: "#cc00cc"}
    fig, ax = plt.subplots(figsize=(13, 9.8))
    ax.imshow(img, interpolation="nearest")
    for (r, c), cell in cells.items():
        a = int(assign[r, c])
        ax.add_patch(Rectangle((c * ps - 0.5, r * ps - 0.5), ps, ps,
                               facecolor=colours[a], alpha=0.30 if a > 0 else 0.40,
                               edgecolor=colours[a], lw=1.4,
                               hatch="//" if a < 0 else None))
        tag = SPLIT[a][0].upper() if a > 0 else ""
        ax.text(c * ps + ps / 2, r * ps + ps / 2, f"{tag}\n{cell['pos']}+",
                ha="center", va="center", fontsize=7)
    ax.add_patch(Rectangle((-0.5, -0.5), W, H, fill=False, ls="--", ec="k", lw=1))
    ax.set_xlim(-0.5, labels.shape[1] - 0.5)
    ax.set_ylim(labels.shape[0] - 0.5, -0.5)
    ax.set_title("Spatial split of patches (number = positive pixels, dashed = real image edge)\n"
                 "background: red = loss candidate, green = stable candidate, grey = unknown")
    ax.legend(handles=[Patch(color=colours[1], alpha=.5, label="train"),
                       Patch(color=colours[2], alpha=.5, label="val"),
                       Patch(color=colours[3], alpha=.5, label="test"),
                       Patch(color=colours[-1], alpha=.5, label="spatial buffer"),
                       Patch(color=colours[-2], alpha=.5, label="excluded (invalid/few labels)"),
                       Patch(color=colours[-3], alpha=.5, label="removed (shared hotspot)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=6, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_class_distribution(summary, path):
    names = ["train", "val", "test"]
    pos = [summary[n]["positive_pixels"] for n in names]
    neg = [summary[n]["negative_pixels"] for n in names]
    unk = [summary[n]["unknown_pixels"] for n in names]
    x = np.arange(3)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    for k, (vals, lab, col) in enumerate(((neg, "0 stable", "#2ca02c"),
                                          (pos, "1 loss", "#d62728"),
                                          (unk, "255 unknown", "#999999"))):
        bars = a1.bar(x + (k - 1) * 0.27, vals, 0.27, label=lab, color=col)
        for b, v in zip(bars, vals):
            a1.text(b.get_x() + b.get_width() / 2, max(v, 1) * 1.1, f"{v:,}",
                    ha="center", fontsize=7, rotation=90)
    a1.set_yscale("log")
    a1.set_xticks(x)
    a1.set_xticklabels(names)
    a1.set_ylabel("pixels (log scale)")
    a1.set_title("Pixels per split and label")
    a1.legend()
    share = [100 * p / max(p + n, 1) for p, n in zip(pos, neg)]
    bars = a2.bar(names, share, color="#d62728")
    for b, s_, n in zip(bars, share, names):
        a2.text(b.get_x() + b.get_width() / 2, s_, f"{s_:.2f}%\n{summary[n]['hotspots']} hotspots",
                ha="center", va="bottom", fontsize=8)
    a2.set_ylabel("positive share of labelled pixels (%)")
    a2.set_title("Class balance (val/test are NOT rebalanced)")
    a2.set_ylim(0, max(share + [1]) * 1.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_examples(rng, patch_ids, path):
    picks = []
    for name in ("train", "val", "test"):
        lab = np.load(DATASET_DIR / f"{name}_labels.npy", mmap_mode="r")
        if lab.shape[0] == 0:
            continue
        posn = np.array([int((lab[i] == 1).sum()) for i in range(lab.shape[0])])
        if posn.max() == 0:
            continue
        top = int(posn.argmax())
        picks.append((name, top))
        others = [int(i) for i in np.nonzero(posn > 0)[0] if i != top]
        if others:
            picks.append((name, int(rng.choice(others))))
    if not picks:
        print("   [WARN] no patches with positives - examples figure skipped")
        return
    cmap = ListedColormap(["#2ca02c", "#d62728", "#bbbbbb"])
    fig, axes = plt.subplots(len(picks), 3, figsize=(10.5, 3.4 * len(picks)), squeeze=False)
    for row, (name, i) in enumerate(picks):
        img = np.load(DATASET_DIR / f"{name}_images.npy", mmap_mode="r")[i]
        lab = np.load(DATASET_DIR / f"{name}_labels.npy", mmap_mode="r")[i]
        val = np.load(DATASET_DIR / f"{name}_valid.npy", mmap_mode="r")[i] == 1
        for col, (idx, title) in enumerate((([2, 1, 0], "2019 RGB"), ([6, 5, 4], "2026 RGB"))):
            rgb = np.moveaxis(np.asarray(img[idx]), 0, 2)
            rgb = np.clip(rgb / 0.25, 0, 1) ** 0.6     # fixed stretch, same for all
            rgb[~val] = 0
            axes[row, col].imshow(rgb)
            axes[row, col].set_title(f"{name} {patch_ids[name][i]} - {title}", fontsize=8)
        axes[row, 2].imshow(np.where(lab == 255, 2, lab), cmap=cmap, vmin=-0.5, vmax=2.5,
                            interpolation="nearest")
        axes[row, 2].set_title(f"labels (red=loss cand., n={int((lab == 1).sum())})", fontsize=8)
        for a in axes[row]:
            a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Example patches (weak labels, unverified)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    args = parse_args()
    ps, B, mode = args.patch_size, args.buffer_patches, args.edge_mode
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    if ps < 16 or B < 0:
        fatal("patch-size must be >= 16 and buffer-patches >= 0")

    print("=" * 70)
    print("ForestWatch AI - Day 4: dataset preparation")
    print("=" * 70)
    print(f"patch={ps} buffer={B} patch(es) edge-mode={mode} seed={args.seed}")
    if ps % 32:
        print("   [WARN] patch size is not a multiple of 32; a 5-level U-Net may need padding")

    # 1. discover + validate
    section("Discovering inputs")
    band_paths, dates = discover_inputs()
    for y in YEARS:
        print(f"   {y}: dates in filenames {dates[y]}")
    for i, (n, p) in enumerate(band_paths):
        print(f"   channel {i}: {n:10s} <- {rel(p)}")
    section("Grid validation (CRS, transform, bounds, dimensions)")
    ref, _ = validate_grids(band_paths)
    H, W = ref["shape"]
    nr, nc = grid_dims(H, W, ps, mode)
    if nr < 3 + 2 * B and nc < 3 + 2 * B:
        fatal(f"Patch grid {nr}x{nc} too small for 3 regions with buffer {B}")
    Hp, Wp = nr * ps, nc * ps
    section("Patch grid and image edges")
    print(f"   image {H}x{W} -> grid {nr} rows x {nc} cols of {ps}px = {Hp}x{Wp}")
    if mode == "pad":
        padded = Hp * Wp - H * W
        omitted = 0
        print(f"   PADDING: {padded:,} pixels ({100 * padded / (Hp * Wp):.2f}% of grid) added at "
              f"bottom/right as INVALID (input 0, label 255, valid 0)")
    else:
        padded = 0
        omitted = H * W - Hp * Wp
        print(f"   OMITTED: {omitted:,} pixels ({100 * omitted / (H * W):.2f}% of image) dropped "
              f"at bottom/right")

    # 2. load
    stack, valid, labels, ids, linfo = load_arrays(band_paths, H, W, Hp, Wp)
    if mode == "drop":
        print(f"   positives omitted by cropping: "
              f"{linfo['positives_source'] - linfo['positives_gridded']:,}")

    # 3. cell statistics
    section("Patch eligibility")
    cells = build_cells(labels, valid, ids, H, W, ps, nr, nc)
    E = np.zeros((nr, nc), bool)
    V = np.zeros((nr, nc), np.int64)
    P = np.zeros((nr, nc), np.int64)
    N = np.zeros((nr, nc), np.int64)
    for (r, c), d in cells.items():
        E[r, c] = d["ineligible"] == ""
        V[r, c], P[r, c], N[r, c] = d["valid"], d["pos"], d["neg"]
    print(f"   total grid patches: {nr * nc}; eligible: {int(E.sum())}")
    for reason in ("mostly padding/invalid input", "too few labelled pixels"):
        k = sum(1 for d in cells.values() if d["ineligible"] == reason)
        print(f"   excluded - {reason}: {k}")
    hs = {}
    for (r, c), d in cells.items():
        if d["ineligible"] == "":
            for hid, n in d["hot"].items():
                hs.setdefault(hid, []).append(((r, c), n))
    eligible_valid = int(V[E].sum())

    # 4. split search
    section("Spatial split search (geometry and label counts only)")
    results = []
    for orient, roles, sizes in enumerate_layouts(nr, nc, B):
        a0 = make_assignment(orient, roles, sizes, B, nr, nc)
        res = evaluate(a0, E, V, P, N, hs, eligible_valid)
        res.update(orient=orient, roles=roles, sizes=sizes)
        results.append(res)
    if not results:
        fatal("No layouts possible - grid too small for this buffer")
    feasible = [r for r in results if not r["violations"]]
    print(f"   layouts evaluated: {len(results)}; meeting all minimum-content rules: {len(feasible)}")
    ranked = sorted(results, key=lambda r: (len(r["violations"]), r["score"]))
    best = min(feasible, key=lambda r: r["score"]) if feasible else ranked[0]
    for k, r in enumerate(ranked[:5]):
        order = ">".join(f"{SPLIT[x]}[{s}]" for x, s in zip(r["roles"], r["sizes"]))
        print(f"   #{k + 1} {r['orient']}: {order} score={r['score']:.3f} "
              f"violations={len(r['violations'])}")
    order = " | buffer | ".join(f"{SPLIT[x]}[{s} {best['orient'][:-1]}(s)]"
                                 for x, s in zip(best["roles"], best["sizes"]))
    print(f"   CHOSEN ({best['orient']}): {order}  score={best['score']:.3f}")
    assign = best["assign"]
    print(f"   patches removed to prevent hotspot sharing: {best['removed_shared']}")

    if best["violations"]:
        print("\n   [PROBLEM] No split satisfies the minimum-content rules:")
        for v in best["violations"]:
            print(f"      - {v}")
        print("   Best attempt is shown above. Options: smaller --patch-size, "
              "--buffer-patches 0, or lower MIN_* thresholds (documented in the script).")
        if not args.allow_incomplete:
            print("   NOT writing a dataset. (Use --allow-incomplete to write it anyway.)")
            sys.exit(2)
        print("   --allow-incomplete given: writing dataset marked usable=false.")

    splits_cells = {s: sorted(rc for rc in cells if assign[rc] == s) for s in (1, 2, 3)}
    patch_ids = {SPLIT[s]: [f"r{r:02d}_c{c:02d}" for r, c in splits_cells[s]] for s in (1, 2, 3)}

    # 5. write arrays
    section("Writing arrays (data/dataset)")
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    for s in (1, 2, 3):
        write_split(SPLIT[s], splits_cells[s], stack, labels, valid, ids, ps)
        print(f"   {SPLIT[s]:5s}: {len(splits_cells[s])} patches")
    index_of = {rc: i for s in (1, 2, 3) for i, rc in enumerate(splits_cells[s])}

    # 6. normalisation (train only)
    section("Normalisation statistics (TRAIN split only)")
    mean, std, n_px, n_patches = compute_normalization()
    for name, m, sd in zip(CHANNEL_NAMES, mean, std):
        print(f"   {name:10s} mean={m:.6f} std={sd:.6f}")
    norm = {"source_split": "train", "channel_names": CHANNEL_NAMES,
            "mean": mean.tolist(), "std": std.tolist(), "n_valid_pixels": int(n_px),
            "n_patches": int(n_patches),
            "method": "population mean/std (ddof=0) over valid==1 pixels of train patches, raw reflectance",
            "apply": "x_norm = (x - mean[c]) / std[c]; then multiply by valid mask so invalid pixels = 0"}
    with open(DATASET_DIR / "normalization.json", "w", encoding="utf-8") as f:
        json.dump(norm, f, indent=2, default=jsonable)

    # 7. summary, class weights, manifest, config
    summary = {}
    for s in (1, 2, 3):
        cl = splits_cells[s]
        pos = sum(cells[rc]["pos"] for rc in cl)
        neg = sum(cells[rc]["neg"] for rc in cl)
        hot = sorted({h for rc in cl for h in cells[rc]["hot"]})
        summary[SPLIT[s]] = {"patches": len(cl), "valid_pixels": sum(cells[rc]["valid"] for rc in cl),
                             "positive_pixels": pos, "negative_pixels": neg,
                             "unknown_pixels": len(cl) * ps * ps - pos - neg,
                             "hotspots": len(hot), "hotspot_ids": hot}
    tr = summary["train"]
    pw = tr["negative_pixels"] / tr["positive_pixels"] if tr["positive_pixels"] else None
    weights = {"computed_from": "train labels only",
               "train_positive_pixels": tr["positive_pixels"],
               "train_negative_pixels": tr["negative_pixels"],
               "positive_class_weight_neg_over_pos": pw,
               "positive_class_weight_sqrt": float(np.sqrt(pw)) if pw else None,
               "note": "Ignore label 255 in the loss. Try sqrt weight if neg/pos is unstable."}

    rows = []
    for (r, c) in sorted(cells):
        d, a = cells[(r, c)], int(assign[r, c])
        if a > 0:
            split, reason = SPLIT[a], ""
        elif a == -1:
            split, reason = "buffer", "spatial buffer between splits"
        elif a == -3:
            split, reason = "excluded", "removed: hotspot shared with another split"
        else:
            split, reason = "excluded", d["ineligible"]
        rows.append({"patch_id": f"r{r:02d}_c{c:02d}", "split": split, "reason": reason,
                     "grid_row": r, "grid_col": c, "row_off": d["r0"], "col_off": d["c0"],
                     "patch_size": ps, "index_in_split": index_of.get((r, c), -1),
                     "valid_pixels": d["valid"], "padded_pixels": d["padded"],
                     "positive_pixels": d["pos"], "negative_pixels": d["neg"],
                     "unknown_pixels": ps * ps - d["pos"] - d["neg"],
                     "n_hotspots": len(d["hot"]),
                     "hotspot_ids": ";".join(str(h) for h in sorted(d["hot"]))})
    with open(DATASET_DIR / "patch_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(rows)

    kept_valid = sum(v["valid_pixels"] for v in summary.values())
    config = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "rasterio": rasterio.__version__},
        "usable": not best["violations"], "issues": best["violations"],
        "seed": args.seed, "patch_size": ps, "buffer_patches": B,
        "channel_names": CHANNEL_NAMES,
        "label_values": {"0": "stable vegetation candidate (weak)",
                         "1": "vegetation loss candidate (weak)",
                         "255": "unknown/excluded - ignore in loss, NOT negative"},
        "raster": {"height": H, "width": W, "crs": str(ref["crs"]),
                   "transform": list(tuple(ref["transform"])[:6]), "bounds": list(ref["bounds"])},
        "grid": {"rows": nr, "cols": nc, "padded_height": Hp, "padded_width": Wp,
                 "edge_mode": mode, "padded_pixels": padded, "omitted_pixels": omitted},
        "source_files": {"bands": {n: rel(p) for n, p in band_paths},
                         "labels": rel(LABEL_FILE), "hotspot_ids": rel(HOTSPOT_FILE)},
        "eligibility": {"min_valid_fraction": MIN_VALID_FRACTION,
                        "min_labelled_fraction": MIN_LABELLED_FRACTION},
        "targets": {SPLIT[k]: v for k, v in TARGET.items()},
        "minimums": {"positive_pixels": MIN_POS_PIXELS, "negative_pixels": MIN_NEG_PIXELS,
                     "hotspots": MIN_HOTSPOTS},
        "layout": {"orientation": best["orient"],
                   "roles_in_order": [SPLIT[x] for x in best["roles"]],
                   "strip_sizes_patches": list(best["sizes"]), "score": best["score"],
                   "patches_removed_for_shared_hotspots": best["removed_shared"],
                   "selection": "minimise deviation from 70/15/15 area and positive share; "
                                "label counts and geometry only; no model performance used"},
        "split_summary": summary,
        "area_share": {k: v["valid_pixels"] / kept_valid if kept_valid else None
                       for k, v in summary.items()},
        "class_weights": weights,
        "input_validity": {"labelled_pixels_forced_to_unknown": linfo["invalid_labelled"]},
        "files": {"arrays": [f"{s}_{k}.npy" for s in SPLIT.values()
                             for k in ("images", "labels", "valid", "hotspot_ids")],
                  "manifest": "patch_manifest.csv", "normalization": "normalization.json"},
        "limitations": LIMITATIONS,
    }
    with open(DATASET_DIR / "dataset_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, default=jsonable)

    # 8. figures
    section("Figures")
    OUT_DIR.mkdir(exist_ok=True)
    plot_split_map(labels, assign, cells, ps, H, W, OUT_DIR / "dataset_split_map.png")
    plot_class_distribution(summary, OUT_DIR / "dataset_class_distribution.png")
    plot_examples(rng, patch_ids, OUT_DIR / "dataset_patch_examples.png")
    for n in ("dataset_split_map.png", "dataset_class_distribution.png", "dataset_patch_examples.png"):
        print(f"   outputs/{n}")

    # 9. terminal summary
    print("\n" + "=" * 70)
    print("DATASET SUMMARY")
    print("=" * 70)
    print(f"   {'split':6s}{'patches':>8s}{'area%':>8s}{'neg px':>11s}{'pos px':>9s}"
          f"{'pos%':>8s}{'unknown px':>12s}{'hotspots':>9s}")
    for k, v in summary.items():
        lab = v["positive_pixels"] + v["negative_pixels"]
        print(f"   {k:6s}{v['patches']:8d}{100 * v['valid_pixels'] / max(kept_valid, 1):7.1f}%"
              f"{v['negative_pixels']:11,d}{v['positive_pixels']:9,d}"
              f"{100 * v['positive_pixels'] / max(lab, 1):7.2f}%{v['unknown_pixels']:12,d}"
              f"{v['hotspots']:9d}")
    all_h = [set(v["hotspot_ids"]) for v in summary.values()]
    shared = (all_h[0] & all_h[1]) | (all_h[0] & all_h[2]) | (all_h[1] & all_h[2])
    print(f"   hotspot IDs shared between splits: {len(shared)} (must be 0)")
    print(f"   recommended positive class weight (train only): neg/pos = {pw:.2f}, "
          f"sqrt = {weights['positive_class_weight_sqrt']:.2f}" if pw else
          "   no training positives - class weight undefined")
    print(f"   buffer between splits: {B} patch(es) = {B * ps} px")
    print(f"   dataset usable: {config['usable']}")
    for f in sorted(DATASET_DIR.iterdir()):
        print(f"      {f.name:28s}{f.stat().st_size / 1e6:9.2f} MB")
    print(f"   elapsed: {time.time() - t0:.1f} s")
    print("\nLIMITATIONS: " + LIMITATIONS)
    print("=" * 70)
    print("Next: python scripts\\verify_dataset.py")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        traceback.print_exc()
        print(f"\n[FATAL] Unexpected error: {exc}")
        sys.exit(1)