
"""
ForestWatch-AI - Day 5
Full-image U-Net inference using overlapping sliding windows.

Outputs:
    data/processed/ai_loss_probability.tif
    data/processed/ai_loss_prediction.tif
    data/processed/ai_inference_valid_mask.tif
    outputs/ai_full_image_prediction.png
    outputs/ai_inference_summary.json

Predictions represent candidate vegetation loss,
not independently confirmed deforestation.
"""

import argparse
import json
import time

import numpy as np
import rasterio
import torch

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

from model import UNet

from common import (
    ROOT,
    PROC_DIR,
    OUT_DIR,
    require_files,
    grid_of,
    compare_grids,
    read_band,
    finite_valid,
    save_geotiff,
    fatal,
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = ROOT / "models" / "best_unet.pth"

NORMALIZATION_PATH = (
    ROOT / "data" / "dataset" / "normalization.json"
)

COMPARABLE_PATH = (
    PROC_DIR / "ndvi_comparable_mask.tif"
)

YEARS = ["2019", "2026"]

BANDS = ["B02", "B03", "B04", "B08"]

CHANNEL_NAMES = [
    f"{year}_{band}"
    for year in YEARS
    for band in BANDS
]

EXPECTED_THRESHOLD = 0.20

PROB_NODATA = -9999.0
MASK_NODATA = 255


# ============================================================
# ARGUMENTS
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="ForestWatch-AI full-image inference"
    )

    parser.add_argument(
        "--stride",
        type=int,
        default=64
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4
    )

    return parser.parse_args()


# ============================================================
# GRID VERIFICATION
# ============================================================

def verify_grid(path, reference_grid):

    problems = compare_grids(
        reference_grid,
        grid_of(path)
    )

    if problems:
        fatal(
            f"Grid mismatch: {path.name}: "
            + "; ".join(problems)
        )


# ============================================================
# MODEL LOADING
# ============================================================

def load_model():

    if not MODEL_PATH.exists():
        fatal("Trained model checkpoint not found.")

    if not NORMALIZATION_PATH.exists():
        fatal("Normalization configuration not found.")

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    if checkpoint.get("smoke_test", True):
        fatal("Smoke-test checkpoint is not allowed.")

    if checkpoint.get("architecture") != "UNet":
        fatal("Unexpected model architecture.")

    if checkpoint.get("in_channels") != 8:
        fatal("Expected eight input channels.")

    if checkpoint.get("channel_names") != CHANNEL_NAMES:
        fatal("Checkpoint channel order mismatch.")

    with open(
        NORMALIZATION_PATH,
        "r",
        encoding="utf-8"
    ) as f:
        normalization = json.load(f)

    if normalization != checkpoint["normalization"]:
        fatal("Checkpoint normalization mismatch.")

    if normalization["source_split"] != "train":
        fatal("Normalization must come from training data.")

    if normalization["channel_names"] != CHANNEL_NAMES:
        fatal("Normalization channel order mismatch.")

    mean = np.asarray(
        normalization["mean"],
        dtype=np.float32
    ).reshape(8, 1, 1)

    std = np.asarray(
        normalization["std"],
        dtype=np.float32
    ).reshape(8, 1, 1)

    if not np.isfinite(mean).all():
        fatal("Invalid normalization means.")

    if not np.isfinite(std).all() or np.any(std <= 0):
        fatal("Invalid normalization standard deviations.")

    std = np.maximum(std, 1e-6)

    threshold = float(checkpoint["threshold"])

    if not np.isclose(
        threshold,
        EXPECTED_THRESHOLD,
        atol=1e-7,
        rtol=0
    ):
        fatal("Unexpected prediction threshold.")

    patch_size = int(checkpoint["patch_size"])

    if patch_size != 128:
        fatal("Unexpected model patch size.")

    model = UNet(
        in_channels=checkpoint["in_channels"],
        base_channels=checkpoint["base_channels"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nMODEL INFORMATION")
    print("-" * 60)
    print("Architecture: U-Net")
    print("Device: CPU")
    print("Best epoch:", checkpoint["epoch"])
    print("Trainable parameters:", f"{parameters:,}")
    print("Patch size:", patch_size)
    print("Threshold:", threshold)
    print("Normalization: verified")

    return (
        model,
        checkpoint,
        mean,
        std,
        threshold,
        patch_size,
        parameters
    )


# ============================================================
# SATELLITE INPUT
# ============================================================

def load_satellite_data():

    if not COMPARABLE_PATH.exists():
        fatal("Comparable mask not found.")

    reference_grid = grid_of(COMPARABLE_PATH)

    height, width = reference_grid["shape"]

    with rasterio.open(COMPARABLE_PATH) as src:

        comparable = src.read(1)

        if not np.isin(comparable, [0, 1]).all():
            fatal("Unexpected comparable mask values.")

        valid = (
            (comparable == 1)
            & (src.read_masks(1) > 0)
        )

    comparable_count = int(valid.sum())

    stack = np.zeros(
        (8, height, width),
        dtype=np.float32
    )

    channel = 0
    source_files = []

    print("\nSATELLITE INPUTS")
    print("-" * 60)

    for year in YEARS:

        files, dates = require_files(
            year,
            needed=BANDS
        )

        print(f"\nYear: {year}")
        print("Dates:", dates)

        for band in BANDS:

            path = files[band]

            verify_grid(path, reference_grid)

            arr, dmask, info = read_band(path)

            if info["count"] != 1:
                fatal(f"Expected one band: {path.name}")

            band_valid = finite_valid(
                arr,
                dmask,
                info["nodata"]
            )

            valid &= band_valid

            stack[channel] = arr

            source_files.append(
                str(path.relative_to(ROOT))
            )

            print(
                f"  {band}: "
                f"{int(band_valid.sum()):,} valid pixels"
            )

            channel += 1

    if not valid.any():
        fatal("No valid inference pixels.")

    stack[:, ~valid] = 0.0

    if not np.isfinite(stack).all():
        fatal("Non-finite satellite input values.")

    print("\nDimensions:", width, "x", height)
    print("CRS:", reference_grid["crs"])
    print("Comparable pixels:", f"{comparable_count:,}")
    print("Final valid pixels:", f"{int(valid.sum()):,}")
    print(
        "Additional excluded pixels:",
        comparable_count - int(valid.sum())
    )

    return stack, valid, reference_grid, source_files


# ============================================================
# SLIDING WINDOWS
# ============================================================

def window_starts(length, patch_size, stride):

    if length <= patch_size:
        return [0]

    starts = list(
        range(
            0,
            length - patch_size + 1,
            stride
        )
    )

    final_start = length - patch_size

    if starts[-1] != final_start:
        starts.append(final_start)

    return starts


def blending_window(patch_size):

    # Positive Hann window prevents zero-weight boundaries.

    one_d = np.hanning(
        patch_size
    ).astype(np.float32)

    weights = np.outer(one_d, one_d)

    weights = np.maximum(weights, 0.01)

    return weights.astype(np.float32)


# ============================================================
# FULL IMAGE INFERENCE
# ============================================================

def predict_image(
    model,
    stack,
    valid,
    mean,
    std,
    patch_size,
    stride,
    batch_size
):

    start_time = time.perf_counter()

    _, height, width = stack.shape

    padded_height = max(height, patch_size)
    padded_width = max(width, patch_size)

    normalized = np.zeros(
        (8, padded_height, padded_width),
        dtype=np.float32
    )

    normalized[:, :height, :width] = (
        stack - mean
    ) / std

    valid_padded = np.zeros(
        (padded_height, padded_width),
        dtype=bool
    )

    valid_padded[:height, :width] = valid

    # Match the training loader:
    # normalize first, then zero invalid pixels.

    normalized[:, ~valid_padded] = 0.0

    if not np.isfinite(normalized).all():
        fatal("Non-finite normalized input.")

    rows = window_starts(
        padded_height,
        patch_size,
        stride
    )

    cols = window_starts(
        padded_width,
        patch_size,
        stride
    )

    windows = [
        (r, c)
        for r in rows
        for c in cols
    ]

    weights = blending_window(patch_size)

    probability_sum = np.zeros(
        (padded_height, padded_width),
        dtype=np.float32
    )

    weight_sum = np.zeros_like(probability_sum)

    total_windows = len(windows)

    print("\nFULL IMAGE INFERENCE")
    print("-" * 60)
    print("Patch size:", patch_size)
    print("Stride:", stride)
    print("Batch size:", batch_size)
    print("Total windows:", total_windows)
    print("Starting CPU inference...\n")

    with torch.inference_mode():

        for offset in range(
            0,
            total_windows,
            batch_size
        ):

            batch_windows = windows[
                offset:offset + batch_size
            ]

            batch = np.stack([
                normalized[
                    :,
                    r:r + patch_size,
                    c:c + patch_size
                ]
                for r, c in batch_windows
            ])

            tensor = torch.from_numpy(batch)

            logits = model(tensor)

            expected_shape = (
                len(batch_windows),
                1,
                patch_size,
                patch_size
            )

            if tuple(logits.shape) != expected_shape:
                fatal("Unexpected model output shape.")

            if not torch.isfinite(logits).all():
                fatal("Non-finite model logits.")

            probabilities = (
                torch.sigmoid(logits)
                .squeeze(1)
                .cpu()
                .numpy()
            )

            for prob, (r, c) in zip(
                probabilities,
                batch_windows
            ):

                probability_sum[
                    r:r + patch_size,
                    c:c + patch_size
                ] += prob * weights

                weight_sum[
                    r:r + patch_size,
                    c:c + patch_size
                ] += weights

            completed = min(
                offset + batch_size,
                total_windows
            )

            elapsed = (
                time.perf_counter() - start_time
            )

            if (
                offset == 0
                or completed % 20 == 0
                or completed == total_windows
            ):

                print(
                    f"Windows: {completed}/{total_windows}"
                    f" | {100 * completed / total_windows:.1f}%"
                    f" | Elapsed: {elapsed:.1f}s",
                    flush=True
                )

    probability_sum = probability_sum[
        :height, :width
    ]

    weight_sum = weight_sum[
        :height, :width
    ]

    if np.any(weight_sum[valid] <= 0):
        fatal("Some valid pixels received no prediction.")

    probability = np.full(
        (height, width),
        PROB_NODATA,
        dtype=np.float32
    )

    probability[valid] = (
        probability_sum[valid]
        / weight_sum[valid]
    )

    if not np.isfinite(probability[valid]).all():
        fatal("Non-finite prediction probabilities.")

    if (
        np.any(probability[valid] < -1e-6)
        or np.any(probability[valid] > 1.0 + 1e-6)
    ):
        fatal("Probability values outside valid range.")

    probability[valid] = np.clip(
        probability[valid],
        0.0,
        1.0
    )

    elapsed = time.perf_counter() - start_time

    print("\nInference completed.")
    print(f"Elapsed time: {elapsed:.2f} seconds")

    return probability, total_windows, elapsed


# ============================================================
# AREA CALCULATION
# ============================================================

def calculate_pixel_area(reference_grid):

    crs = reference_grid["crs"]

    if crs is None or not crs.is_projected:
        fatal("Projected CRS required for area calculation.")

    unit, factor = crs.linear_units_factor

    if not np.isclose(factor, 1.0):
        fatal("Expected projected metre-based coordinates.")

    t = reference_grid["transform"]

    pixel_area = abs(
        t.a * t.e - t.b * t.d
    )

    if not np.isfinite(pixel_area) or pixel_area <= 0:
        fatal("Invalid pixel area.")

    return float(pixel_area)


# ============================================================
# VISUALIZATION
# ============================================================

def create_visualization(
    stack,
    probability,
    prediction,
    valid,
    threshold,
    loss_area_ha
):

    rgb_2019 = np.clip(
        stack[[2, 1, 0]].transpose(1, 2, 0)
        * 3.5,
        0,
        1
    )

    rgb_2026 = np.clip(
        stack[[6, 5, 4]].transpose(1, 2, 0)
        * 3.5,
        0,
        1
    )

    rgb_2019[~valid] = 0.45
    rgb_2026[~valid] = 0.45

    masked_probability = np.ma.masked_where(
        ~valid,
        probability
    )

    probability_cmap = plt.get_cmap(
        "inferno"
    ).copy()

    probability_cmap.set_bad("#999999")

    display_prediction = prediction.copy()

    display_prediction[
        display_prediction == MASK_NODATA
    ] = 2

    mask_cmap = ListedColormap([
        "#276749",
        "#e53935",
        "#999999"
    ])

    mask_norm = BoundaryNorm(
        [-0.5, 0.5, 1.5, 2.5],
        mask_cmap.N
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(15, 11)
    )

    axes[0, 0].imshow(rgb_2019)
    axes[0, 0].set_title("2019 satellite imagery")

    axes[0, 1].imshow(rgb_2026)
    axes[0, 1].set_title("2026 satellite imagery")

    im = axes[1, 0].imshow(
        masked_probability,
        cmap=probability_cmap,
        vmin=0,
        vmax=1
    )

    axes[1, 0].set_title(
        "AI candidate-loss score"
    )

    fig.colorbar(
        im,
        ax=axes[1, 0],
        fraction=0.046,
        pad=0.04
    )

    axes[1, 1].imshow(
        display_prediction,
        cmap=mask_cmap,
        norm=mask_norm
    )

    axes[1, 1].set_title(
        f"AI prediction | Threshold {threshold:.2f}"
    )

    axes[1, 1].legend(
        handles=[
            Patch(
                color="#276749",
                label="Predicted non-loss"
            ),
            Patch(
                color="#e53935",
                label="Candidate loss"
            ),
            Patch(
                color="#999999",
                label="Invalid / excluded"
            )
        ],
        loc="lower left",
        fontsize=8
    )

    for ax in axes.flat:
        ax.axis("off")

    fig.suptitle(
        "ForestWatch-AI | Full-image U-Net inference\n"
        f"Predicted candidate loss: {loss_area_ha:,.2f} ha",
        fontsize=16,
        fontweight="bold"
    )

    fig.text(
        0.5,
        0.015,
        "Experimental predictions from NDVI-derived weak labels. "
        "Not confirmed deforestation.",
        ha="center",
        fontsize=10
    )

    fig.tight_layout(
        rect=[0, 0.04, 1, 0.93]
    )

    path = OUT_DIR / "ai_full_image_prediction.png"

    fig.savefig(
        path,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", path.name)


# ============================================================
# OUTPUT VERIFICATION
# ============================================================

def verify_outputs(
    probability_path,
    prediction_path,
    valid_path,
    reference_grid,
    expected_valid,
    expected_probability,
    expected_prediction,
    threshold
):

    print("\nOUTPUT VERIFICATION")
    print("-" * 60)

    for path in [
        probability_path,
        prediction_path,
        valid_path
    ]:

        verify_grid(path, reference_grid)

        print("Grid verified:", path.name)

    with rasterio.open(probability_path) as src:

        probability = src.read(1)

        if src.nodata != PROB_NODATA:
            fatal("Incorrect probability NoData.")

        if src.dtypes[0] != "float32":
            fatal("Incorrect probability dtype.")

        if not np.array_equal(
            src.read_masks(1) > 0,
            expected_valid
        ):
            fatal("Probability internal mask mismatch.")

    with rasterio.open(prediction_path) as src:

        prediction = src.read(1)

        if src.nodata != MASK_NODATA:
            fatal("Incorrect prediction NoData.")

        if src.dtypes[0] != "uint8":
            fatal("Incorrect prediction dtype.")

        if not np.array_equal(
            src.read_masks(1) > 0,
            expected_valid
        ):
            fatal("Prediction internal mask mismatch.")

    with rasterio.open(valid_path) as src:

        saved_valid = src.read(1)

        if src.dtypes[0] != "uint8":
            fatal("Incorrect validity mask dtype.")

        if src.nodata is not None:
            fatal("Validity mask should have no NoData.")

    if not np.isin(saved_valid, [0, 1]).all():
        fatal("Invalid validity mask classes.")

    if not np.array_equal(
        saved_valid == 1,
        expected_valid
    ):
        fatal("Saved validity mask mismatch.")

    if not np.array_equal(
        probability,
        expected_probability
    ):
        fatal("Saved probability values changed.")

    if not np.array_equal(
        prediction,
        expected_prediction
    ):
        fatal("Saved prediction values changed.")

    if not np.isin(
        prediction,
        [0, 1, MASK_NODATA]
    ).all():
        fatal("Unexpected prediction classes.")

    if not np.isfinite(
        probability[expected_valid]
    ).all():
        fatal("Non-finite valid probability values.")

    if np.any(
        probability[expected_valid] < 0
    ) or np.any(
        probability[expected_valid] > 1
    ):
        fatal("Invalid probability range.")

    if not np.all(
        probability[~expected_valid] == PROB_NODATA
    ):
        fatal("Invalid probability NoData pixels.")

    if not np.all(
        prediction[~expected_valid] == MASK_NODATA
    ):
        fatal("Invalid prediction NoData pixels.")

    expected = (
        probability[expected_valid] >= threshold
    ).astype(np.uint8)

    if not np.array_equal(
        prediction[expected_valid],
        expected
    ):
        fatal("Probability and threshold mismatch.")

    print("Probability values: PASSED")
    print("Prediction classes: PASSED")
    print("NoData handling: PASSED")
    print("Valid pixel coverage: PASSED")
    print("Threshold consistency: PASSED")
    print("GeoTIFF read-back: PASSED")


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    if args.batch_size < 1:
        fatal("Batch size must be positive.")

    if args.threads < 1:
        fatal("Thread count must be positive.")

    torch.set_num_threads(args.threads)

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("ForestWatch-AI - Full Image Inference")
    print("=" * 60)

    (
        model,
        checkpoint,
        mean,
        std,
        threshold,
        patch_size,
        parameters
    ) = load_model()

    if not 1 <= args.stride <= patch_size:
        fatal("Stride must be between 1 and patch size.")

    (
        stack,
        valid,
        reference_grid,
        source_files
    ) = load_satellite_data()

    probability, windows, elapsed = predict_image(
        model=model,
        stack=stack,
        valid=valid,
        mean=mean,
        std=std,
        patch_size=patch_size,
        stride=args.stride,
        batch_size=args.batch_size
    )

    prediction = np.full(
        valid.shape,
        MASK_NODATA,
        dtype=np.uint8
    )

    prediction[valid] = (
        probability[valid] >= threshold
    ).astype(np.uint8)

    pixel_area = calculate_pixel_area(
        reference_grid
    )

    total_pixels = int(valid.size)

    valid_pixels = int(valid.sum())

    excluded_pixels = total_pixels - valid_pixels

    loss_pixels = int(
        (prediction == 1).sum()
    )

    non_loss_pixels = int(
        (prediction == 0).sum()
    )

    if loss_pixels + non_loss_pixels != valid_pixels:
        fatal("Pixel accounting mismatch.")

    loss_area_ha = (
        loss_pixels * pixel_area / 10000
    )

    loss_area_km2 = (
        loss_pixels * pixel_area / 1000000
    )

    valid_area_km2 = (
        valid_pixels * pixel_area / 1000000
    )

    loss_percentage = (
        100 * loss_pixels / valid_pixels
    )

    probability_path = (
        PROC_DIR / "ai_loss_probability.tif"
    )

    prediction_path = (
        PROC_DIR / "ai_loss_prediction.tif"
    )

    valid_path = (
        PROC_DIR / "ai_inference_valid_mask.tif"
    )

    save_geotiff(
        probability_path,
        probability,
        COMPARABLE_PATH,
        nodata=PROB_NODATA
    )

    save_geotiff(
        prediction_path,
        prediction,
        COMPARABLE_PATH,
        nodata=MASK_NODATA
    )

    save_geotiff(
        valid_path,
        valid.astype(np.uint8),
        COMPARABLE_PATH,
        nodata=None
    )

    verify_outputs(
        probability_path,
        prediction_path,
        valid_path,
        reference_grid,
        valid,
        probability,
        prediction,
        threshold
    )

    create_visualization(
        stack,
        probability,
        prediction,
        valid,
        threshold,
        loss_area_ha
    )

    height, width = valid.shape

    summary = {
        "architecture": "UNet",
        "checkpoint": str(
            MODEL_PATH.relative_to(ROOT)
        ),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "trainable_parameters": parameters,
        "device": "cpu",
        "channel_names": CHANNEL_NAMES,
        "source_files": source_files,
        "width": width,
        "height": height,
        "crs": str(reference_grid["crs"]),
        "patch_size": patch_size,
        "stride": args.stride,
        "batch_size": args.batch_size,
        "inference_windows": windows,
        "threshold": threshold,
        "total_pixels": total_pixels,
        "valid_pixels": valid_pixels,
        "excluded_pixels": excluded_pixels,
        "predicted_loss_pixels": loss_pixels,
        "predicted_non_loss_pixels": non_loss_pixels,
        "pixel_area_m2": pixel_area,
        "valid_area_km2": valid_area_km2,
        "predicted_loss_area_ha": loss_area_ha,
        "predicted_loss_area_km2": loss_area_km2,
        "predicted_loss_percentage": loss_percentage,
        "inference_seconds": elapsed,
        "normalization_source": "train",
        "threshold_modified": False,
        "hotspot_filtering_applied": False,
        "independent_accuracy_evaluation": False,
        "label_type": "NDVI-derived weak labels",
        "limitations": [
            "Predictions are candidate vegetation loss.",
            "Not independently confirmed deforestation.",
            "Full-image inference includes training regions.",
            "Unknown reference regions remain unverified.",
            "Model scores are not calibrated probabilities "
            "of real-world deforestation."
        ]
    }

    summary_path = (
        OUT_DIR / "ai_inference_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4,
            allow_nan=False
        )

    print("\nFULL IMAGE RESULTS")
    print("=" * 60)

    print("Total pixels:", f"{total_pixels:,}")
    print("Valid pixels:", f"{valid_pixels:,}")
    print("Excluded pixels:", f"{excluded_pixels:,}")

    print(
        "Predicted candidate loss:",
        f"{loss_pixels:,} pixels"
    )

    print(
        "Predicted non-loss:",
        f"{non_loss_pixels:,} pixels"
    )

    print(
        "Candidate loss area:",
        f"{loss_area_ha:,.2f} hectares"
    )

    print(
        "Candidate loss area:",
        f"{loss_area_km2:.4f} km2"
    )

    print(
        "Percentage of valid area:",
        f"{loss_percentage:.4f}%"
    )

    print(
        "Inference duration:",
        f"{elapsed:.2f} seconds"
    )

    print("Summary:", summary_path)

    print("\nNOTE:")
    print("Candidate vegetation loss is not confirmed deforestation.")
    print("Unknown reference regions require further validation.")

    print("=" * 60)
    print("RESULT: FULL IMAGE INFERENCE PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
