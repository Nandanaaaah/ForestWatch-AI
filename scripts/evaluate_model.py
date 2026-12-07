
"""
ForestWatch-AI - Day 4
U-Net segmentation model evaluation.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from model import UNet
from dataset import ForestDataset


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"


def calculate_metrics(targets, predictions):

    targets = targets.astype(bool)
    predictions = predictions.astype(bool)

    tp = int(np.sum(predictions & targets))
    tn = int(np.sum(~predictions & ~targets))
    fp = int(np.sum(predictions & ~targets))
    fn = int(np.sum(~predictions & targets))

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    f1 = (
        2 * precision * recall
        / max(precision + recall, 1e-8)
    )

    iou = tp / max(tp + fp + fn, 1)

    accuracy = (
        (tp + tn)
        / max(tp + tn + fp + fn, 1)
    )

    return {
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "accuracy": accuracy
    }


def precision_recall_curve(targets, probabilities):

    targets = targets.astype(np.int64)

    order = np.argsort(
        -probabilities,
        kind="stable"
    )

    scores = probabilities[order]
    labels = targets[order]

    # Group equal probability scores.
    indices = np.r_[
        np.where(np.diff(scores) != 0)[0],
        len(scores) - 1
    ]

    tp = np.cumsum(labels)[indices]
    fp = (indices + 1) - tp

    precision = tp / np.maximum(tp + fp, 1)

    recall = tp / max(int(targets.sum()), 1)

    precision = np.r_[1.0, precision]
    recall = np.r_[0.0, recall]

    average_precision = float(
        np.sum(np.diff(recall) * precision[1:])
    )

    return precision, recall, average_precision


def plot_confusion_matrix(metrics, output_dir):

    matrix = np.array([
        [
            metrics["true_negative"],
            metrics["false_positive"]
        ],
        [
            metrics["false_negative"],
            metrics["true_positive"]
        ]
    ])

    fig, ax = plt.subplots(figsize=(7, 6))

    normalized = matrix / np.maximum(
        matrix.sum(axis=1, keepdims=True), 1
    )

    image = ax.imshow(
        normalized,
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    for i in range(2):
        for j in range(2):

            color = (
                "white"
                if normalized[i, j] > 0.5
                else "black"
            )

            ax.text(
                j, i,
                f"{matrix[i, j]:,}\n"
                f"{normalized[i, j]:.1%}",
                ha="center",
                va="center",
                color=color,
                fontsize=13
            )

    ax.set_xticks(
        [0, 1],
        ["Stable", "Candidate loss"]
    )

    ax.set_yticks(
        [0, 1],
        ["Stable", "Candidate loss"]
    )

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Weak reference label")
    ax.set_title("U-Net confusion matrix")

    fig.colorbar(image, ax=ax)

    fig.tight_layout()

    fig.savefig(
        output_dir / "confusion_matrix.png",
        dpi=160
    )

    plt.close(fig)


def plot_precision_recall(
    precision,
    recall,
    average_precision,
    prevalence,
    output_dir
):

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.step(
        recall,
        precision,
        where="pre",
        label=f"U-Net AP = {average_precision:.4f}"
    )

    ax.axhline(
        prevalence,
        linestyle="--",
        color="gray",
        label="Positive class prevalence"
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curve")

    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)

    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / "precision_recall_curve.png",
        dpi=160
    )

    plt.close(fig)


def make_rgb(image, start):

    # Channel order: B02, B03, B04, B08
    rgb = image[
        [start + 2, start + 1, start]
    ].transpose(1, 2, 0)

    return np.clip(rgb * 3.5, 0, 1)


def plot_predictions(
    dataset,
    probability_maps,
    threshold,
    output_dir
):

    # Select examples using reference labels,
    # not model performance.
    positive_counts = np.sum(
        dataset.labels == 1,
        axis=(1, 2)
    )

    indices = np.argsort(
        -positive_counts
    )[:4]

    cmap = ListedColormap([
        "#2e8b57",
        "#dc2626",
        "#bdbdbd"
    ])

    fig, axes = plt.subplots(
        len(indices),
        5,
        figsize=(16, 3.5 * len(indices)),
        squeeze=False
    )

    titles = [
        "2019 RGB",
        "2026 RGB",
        "Weak reference",
        "Loss probability",
        "Predicted mask"
    ]

    for row, index in enumerate(indices):

        image = np.array(dataset.images[index])
        labels = np.array(dataset.labels[index])
        valid = np.array(
            dataset.valid[index],
            dtype=bool
        )

        probability = probability_maps[index]

        reference = np.full(
            labels.shape, 2, dtype=np.uint8
        )

        reference[valid & (labels == 0)] = 0
        reference[valid & (labels == 1)] = 1

        predicted = (
            probability >= threshold
        ).astype(np.uint8)

        predicted[~valid] = 2

        masked_probability = np.ma.masked_where(
            ~valid, probability
        )

        axes[row, 0].imshow(
            make_rgb(image, 0)
        )

        axes[row, 1].imshow(
            make_rgb(image, 4)
        )

        axes[row, 2].imshow(
            reference,
            cmap=cmap,
            vmin=0,
            vmax=2
        )

        axes[row, 3].imshow(
            masked_probability,
            cmap="inferno",
            vmin=0,
            vmax=1
        )

        axes[row, 4].imshow(
            predicted,
            cmap=cmap,
            vmin=0,
            vmax=2
        )

        for col in range(5):

            axes[row, col].set_title(
                titles[col]
            )

            axes[row, col].axis("off")

        axes[row, 0].set_title(
            f"Patch {index} - 2019 RGB"
        )

    fig.suptitle(
        "ForestWatch-AI: Segmentation examples\n"
        "Green = stable | Red = candidate loss | "
        "Grey = unknown or invalid reference",
        fontsize=13
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.94]
    )

    fig.savefig(
        output_dir / "prediction_examples.png",
        dpi=160
    )

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    args = parser.parse_args()

    if args.smoke_test:

        checkpoint_path = (
            MODEL_DIR / "smoke_test"
            / "best_unet.pth"
        )

        output_dir = OUTPUT_DIR / "smoke_test"

        # Do not expose test data during development.
        split = "val"

    else:

        checkpoint_path = (
            MODEL_DIR / "best_unet.pth"
        )

        output_dir = OUTPUT_DIR
        split = "test"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    if device.type == "cpu":
        torch.set_num_threads(4)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    if checkpoint["smoke_test"] != args.smoke_test:
        raise RuntimeError(
            "Incorrect checkpoint type"
        )

    threshold = float(
        checkpoint["threshold"]
    )

    if not 0 < threshold < 1:
        raise ValueError("Invalid threshold")

    dataset = ForestDataset(
        split=split,
        augment=False
    )

    normalization_path = (
        dataset.dataset_dir / "normalization.json"
    )

    with open(
        normalization_path,
        encoding="utf-8"
    ) as f:

        normalization = json.load(f)

    if normalization != checkpoint["normalization"]:
        raise RuntimeError(
            "Checkpoint normalization mismatch"
        )

    model = UNet(
        in_channels=checkpoint["in_channels"],
        base_channels=checkpoint["base_channels"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0
    )

    all_targets = []
    all_probabilities = []
    probability_maps = []

    print("=" * 60)
    print("ForestWatch-AI - Model evaluation")
    print("=" * 60)

    print("Device:", device)
    print("Dataset split:", split)
    print("Smoke test:", args.smoke_test)
    print("Patches:", len(dataset))
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Fixed threshold:", threshold)

    with torch.inference_mode():

        for images, labels, valid in loader:

            images = images.to(device)

            probabilities = torch.sigmoid(
                model(images).squeeze(1)
            ).cpu()

            if not torch.isfinite(probabilities).all():
                raise RuntimeError(
                    "Non-finite model predictions"
                )

            mask = valid & (labels != 255)

            all_targets.append(
                labels[mask].numpy()
            )

            all_probabilities.append(
                probabilities[mask].numpy()
            )

            probability_maps.append(
                probabilities.numpy()
            )

    targets = np.concatenate(all_targets)

    probabilities = np.concatenate(
        all_probabilities
    )

    probability_maps = np.concatenate(
        probability_maps,
        axis=0
    )

    if len(targets) == 0:
        raise RuntimeError("No labelled pixels")

    if len(np.unique(targets)) != 2:
        raise RuntimeError(
            "Evaluation requires both classes"
        )

    predictions = probabilities >= threshold

    metrics = calculate_metrics(
        targets,
        predictions
    )

    precision, recall, ap = (
        precision_recall_curve(
            targets,
            probabilities
        )
    )

    metrics["average_precision"] = ap

    baseline = calculate_metrics(
        targets,
        np.zeros_like(targets)
    )

    prevalence = float(
        np.mean(targets == 1)
    )

    summary = {
        "split": split,
        "smoke_test": args.smoke_test,
        "checkpoint_epoch": checkpoint["epoch"],
        "threshold": threshold,
        "patches": len(dataset),
        "labelled_pixels": len(targets),
        "positive_pixels": int(
            np.sum(targets == 1)
        ),
        "negative_pixels": int(
            np.sum(targets == 0)
        ),
        "positive_prevalence": prevalence,
        "model_metrics": metrics,
        "all_negative_baseline": baseline,
        "threshold_adjusted_on_evaluation": False,
        "label_type": "NDVI-derived weak labels",
        "limitation": (
            "Agreement with weak labels is not "
            "independently verified deforestation accuracy."
        )
    }

    with open(
        output_dir / "evaluation_metrics.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(summary, f, indent=4)

    plot_confusion_matrix(
        metrics,
        output_dir
    )

    plot_precision_recall(
        precision,
        recall,
        ap,
        prevalence,
        output_dir
    )

    plot_predictions(
        dataset,
        probability_maps,
        threshold,
        output_dir
    )

    print("\nMODEL PERFORMANCE")
    print("-" * 60)

    for key, value in metrics.items():

        if isinstance(value, int):
            print(f"{key}: {value:,}")
        else:
            print(f"{key}: {value:.4f}")

    print("\nALL-NEGATIVE BASELINE")
    print("-" * 60)

    print(
        "Baseline accuracy:",
        round(baseline["accuracy"], 4)
    )

    print(
        "Baseline F1:",
        round(baseline["f1"], 4)
    )

    print(
        "\nLabelled pixels evaluated:",
        len(targets)
    )

    print("Threshold modified: No")
    print("Test set used:", split == "test")
    print("Outputs:", output_dir)

    print("=" * 60)

    if args.smoke_test:
        print("RESULT: EVALUATION SMOKE TEST PASSED")
    else:
        print("RESULT: MODEL EVALUATION COMPLETED")

    print("=" * 60)


if __name__ == "__main__":
    main()
