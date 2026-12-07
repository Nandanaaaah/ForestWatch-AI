
"""
ForestWatch-AI - Day 4
U-Net training with masked weighted BCE and Dice loss.
"""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import UNet
from dataset import ForestDataset


ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

SEED = 42
BATCH_SIZE = 4
LEARNING_RATE = 0.001
PATIENCE = 7
BASE_CHANNELS = 16


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def masked_loss(logits, labels, valid, pos_weight):

    logits = logits.squeeze(1)

    mask = valid & (labels != 255)

    if not mask.any():
        return logits.sum() * 0.0

    selected_logits = logits[mask]
    targets = labels[mask].float()

    bce = F.binary_cross_entropy_with_logits(
        selected_logits,
        targets,
        pos_weight=pos_weight
    )

    probabilities = torch.sigmoid(selected_logits)

    # Dice loss is used when positive labels exist.
    if targets.sum() > 0:

        intersection = (
            probabilities * targets
        ).sum()

        dice = (
            2.0 * intersection + 1e-6
        ) / (
            probabilities.sum()
            + targets.sum()
            + 1e-6
        )

        dice_loss = 1.0 - dice

        return bce + dice_loss

    return bce


def calculate_metrics(tp, tn, fp, fn):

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
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "iou": float(iou),
        "accuracy": float(accuracy)
    }


def run_epoch(
    model,
    loader,
    device,
    pos_weight,
    optimizer=None
):

    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    batches = 0

    tp = tn = fp = fn = 0

    with torch.set_grad_enabled(training):

        for images, labels, valid in loader:

            images = images.to(device)
            labels = labels.to(device)
            valid = valid.to(device)

            mask = valid & (labels != 255)

            if not mask.any():
                continue

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)

            loss = masked_loss(
                logits,
                labels,
                valid,
                pos_weight
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite training loss detected"
                )

            if training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0
                )

                optimizer.step()

            total_loss += loss.item()
            batches += 1

            predictions = (
                torch.sigmoid(logits.squeeze(1))
                >= 0.5
            )

            p = predictions[mask]
            y = labels[mask] == 1

            tp += int((p & y).sum().item())
            tn += int((~p & ~y).sum().item())
            fp += int((p & ~y).sum().item())
            fn += int((~p & y).sum().item())

    if batches == 0:
        raise RuntimeError("No labelled batches found")

    metrics = calculate_metrics(tp, tn, fp, fn)
    metrics["loss"] = total_loss / batches

    return metrics


@torch.no_grad()
def select_threshold(model, loader, device):

    model.eval()

    all_probabilities = []
    all_targets = []

    for images, labels, valid in loader:

        images = images.to(device)

        probabilities = torch.sigmoid(
            model(images).squeeze(1)
        ).cpu()

        mask = valid & (labels != 255)

        all_probabilities.append(
            probabilities[mask].numpy()
        )

        all_targets.append(
            labels[mask].numpy()
        )

    probabilities = np.concatenate(
        all_probabilities
    )

    targets = np.concatenate(all_targets) == 1

    best_threshold = 0.5
    best_f1 = -1.0

    results = []

    for threshold in np.arange(0.10, 0.91, 0.05):

        threshold = round(float(threshold), 2)

        predictions = probabilities >= threshold

        tp = int(np.sum(predictions & targets))
        tn = int(np.sum(~predictions & ~targets))
        fp = int(np.sum(predictions & ~targets))
        fn = int(np.sum(~predictions & targets))

        metrics = calculate_metrics(tp, tn, fp, fn)

        results.append({
            "threshold": threshold,
            **metrics
        })

        if metrics["f1"] > best_f1:

            best_f1 = metrics["f1"]
            best_threshold = threshold

    return best_threshold, best_f1, results


def save_csv(path, rows):

    if not rows:
        return

    with open(
        path, "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def save_training_plot(history, output_dir):

    epochs = [r["epoch"] for r in history]

    fig, axes = plt.subplots(
        1, 2, figsize=(13, 5)
    )

    axes[0].plot(
        epochs,
        [r["train_loss"] for r in history],
        label="Training"
    )

    axes[0].plot(
        epochs,
        [r["val_loss"] for r in history],
        label="Validation"
    )

    axes[0].set_title("Training and validation loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        epochs,
        [r["train_f1"] for r in history],
        label="Training F1"
    )

    axes[1].plot(
        epochs,
        [r["val_f1"] for r in history],
        label="Validation F1"
    )

    axes[1].plot(
        epochs,
        [r["val_iou"] for r in history],
        label="Validation IoU"
    )

    axes[1].set_title("Segmentation performance")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / "training_curves.png",
        dpi=160
    )

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs", type=int, default=30
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError(
            "Epochs and batch size must be positive"
        )

    set_seed(SEED)

    if args.smoke_test:

        args.epochs = 1

        model_dir = MODEL_DIR / "smoke_test"
        output_dir = OUTPUT_DIR / "smoke_test"

    else:

        model_dir = MODEL_DIR
        output_dir = OUTPUT_DIR

    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    if device.type == "cpu":
        torch.set_num_threads(4)

    with open(
        DATASET_DIR / "dataset_config.json",
        encoding="utf-8"
    ) as f:

        config = json.load(f)

    if not config["usable"]:
        raise RuntimeError("Dataset is not usable")

    with open(
        DATASET_DIR / "normalization.json",
        encoding="utf-8"
    ) as f:

        normalization = json.load(f)

    train_dataset = ForestDataset(
        split="train",
        augment=True
    )

    val_dataset = ForestDataset(
        split="val",
        augment=False
    )

    train_labels = train_dataset.labels
    train_valid = train_dataset.valid == 1

    positive = int(
        np.sum((train_labels == 1) & train_valid)
    )

    negative = int(
        np.sum((train_labels == 0) & train_valid)
    )

    if positive == 0 or negative == 0:
        raise RuntimeError(
            "Training requires both label classes"
        )

    weight = float(np.sqrt(negative / positive))

    pos_weight = torch.tensor(
        weight,
        dtype=torch.float32,
        device=device
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    model = UNet(
        in_channels=8,
        base_channels=BASE_CHANNELS
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    print("=" * 60)
    print("ForestWatch-AI - U-Net training")
    print("=" * 60)

    print("Device:", device)
    print("Smoke test:", args.smoke_test)
    print("Training patches:", len(train_dataset))
    print("Validation patches:", len(val_dataset))
    print("Positive pixels:", positive)
    print("Negative pixels:", negative)
    print("Positive class weight:", round(weight, 4))
    print("Epochs:", args.epochs)
    print("Batch size:", args.batch_size)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    history = []

    best_f1 = -1.0
    best_loss = float("inf")
    best_epoch = 0
    no_improvement = 0

    checkpoint_path = model_dir / "best_unet.pth"

    for epoch in range(1, args.epochs + 1):

        train = run_epoch(
            model,
            train_loader,
            device,
            pos_weight,
            optimizer
        )

        val = run_epoch(
            model,
            val_loader,
            device,
            pos_weight
        )

        history.append({
            "epoch": epoch,
            "train_loss": train["loss"],
            "val_loss": val["loss"],
            "train_f1": train["f1"],
            "val_f1": val["f1"],
            "val_precision": val["precision"],
            "val_recall": val["recall"],
            "val_iou": val["iou"],
            "val_accuracy": val["accuracy"]
        })

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train loss: {train['loss']:.4f} | "
            f"Val loss: {val['loss']:.4f} | "
            f"Val F1: {val['f1']:.4f} | "
            f"Val IoU: {val['iou']:.4f}",
            flush=True
        )

        improved = (
            val["f1"] > best_f1 + 1e-8
            or (
                abs(val["f1"] - best_f1) <= 1e-8
                and val["loss"] < best_loss
            )
        )

        if improved:

            best_f1 = val["f1"]
            best_loss = val["loss"]
            best_epoch = epoch
            no_improvement = 0

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "architecture": "UNet",
                "in_channels": 8,
                "base_channels": BASE_CHANNELS,
                "patch_size": 128,
                "epoch": epoch,
                "validation_f1": best_f1,
                "validation_loss": best_loss,
                "threshold": 0.5,
                "normalization": normalization,
                "channel_names": normalization[
                    "channel_names"
                ],
                "positive_class_weight": weight,
                "seed": SEED,
                "smoke_test": args.smoke_test,
                "label_type": "NDVI-derived weak labels"
            }

            torch.save(checkpoint, checkpoint_path)

            print("  Best checkpoint saved")

        else:

            no_improvement += 1

        save_csv(
            output_dir / "training_history.csv",
            history
        )

        if no_improvement >= PATIENCE:

            print("Early stopping triggered")
            break

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    threshold, tuned_f1, threshold_results = (
        select_threshold(
            model,
            val_loader,
            device
        )
    )

    checkpoint["threshold"] = threshold

    checkpoint["validation_f1_tuned"] = tuned_f1

    torch.save(checkpoint, checkpoint_path)

    save_csv(
        output_dir / "validation_thresholds.csv",
        threshold_results
    )

    save_training_plot(history, output_dir)

    summary = {
        "device": str(device),
        "smoke_test": args.smoke_test,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_f1_at_0.5": best_f1,
        "selected_threshold": threshold,
        "validation_f1_tuned": tuned_f1,
        "positive_class_weight": weight,
        "checkpoint": str(checkpoint_path),
        "test_set_used": False,
        "label_type": "NDVI-derived weak labels"
    }

    with open(
        output_dir / "training_summary.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(summary, f, indent=4)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("Best epoch:", best_epoch)
    print("Best validation F1:", round(best_f1, 4))
    print("Selected threshold:", threshold)
    print("Tuned validation F1:", round(tuned_f1, 4))
    print("Checkpoint:", checkpoint_path)
    print("Test set used: No")
    print("=" * 60)

    if args.smoke_test:
        print("RESULT: TRAINING SMOKE TEST PASSED")
    else:
        print("RESULT: MODEL TRAINING COMPLETED")


if __name__ == "__main__":
    main()
