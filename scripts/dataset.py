
"""
ForestWatch-AI - Day 4
PyTorch dataset loader for satellite imagery.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "data" / "dataset"

CHANNEL_NAMES = [
    "2019_B02", "2019_B03",
    "2019_B04", "2019_B08",
    "2026_B02", "2026_B03",
    "2026_B04", "2026_B08"
]


class ForestDataset(Dataset):

    def __init__(
        self,
        split="train",
        dataset_dir=DATASET_DIR,
        augment=False
    ):
        if split not in ("train", "val", "test"):
            raise ValueError("Invalid dataset split")

        self.split = split
        self.dataset_dir = Path(dataset_dir)

        # Augmentation is allowed only during training.
        self.augment = augment and split == "train"

        self.images = np.load(
            self.dataset_dir / f"{split}_images.npy",
            mmap_mode="r"
        )

        self.labels = np.load(
            self.dataset_dir / f"{split}_labels.npy",
            mmap_mode="r"
        )

        self.valid = np.load(
            self.dataset_dir / f"{split}_valid.npy",
            mmap_mode="r"
        )

        # Load training-only normalization statistics.
        with open(
            self.dataset_dir / "normalization.json",
            encoding="utf-8"
        ) as f:
            norm = json.load(f)

        if norm["source_split"] != "train":
            raise ValueError(
                "Normalization must come from training data"
            )

        if norm["channel_names"] != CHANNEL_NAMES:
            raise ValueError("Incorrect channel order")

        self.mean = np.array(
            norm["mean"], dtype=np.float32
        ).reshape(8, 1, 1)

        self.std = np.array(
            norm["std"], dtype=np.float32
        ).reshape(8, 1, 1)

        if not np.isfinite(self.mean).all():
            raise ValueError("Invalid normalization mean")

        if not np.isfinite(self.std).all():
            raise ValueError("Invalid normalization std")

        self.std = np.maximum(self.std, 1e-6)

        n = len(self.images)

        if self.images.shape != (n, 8, 128, 128):
            raise ValueError("Incorrect image dimensions")

        if self.labels.shape != (n, 128, 128):
            raise ValueError("Incorrect label dimensions")

        if self.valid.shape != self.labels.shape:
            raise ValueError("Invalid mask dimensions")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image = np.array(
            self.images[index], dtype=np.float32
        )

        label = np.array(
            self.labels[index], dtype=np.uint8
        )

        valid = np.array(
            self.valid[index], dtype=bool
        )

        # Preserve unknown labels.
        label[~valid] = 255

        # Normalize using training statistics.
        image = (image - self.mean) / self.std

        # Invalid pixels remain zero after normalization.
        image[:, ~valid] = 0.0

        # Apply identical transformations to all arrays.
        if self.augment:

            # Horizontal flip
            if torch.rand(1).item() < 0.5:
                image = np.flip(image, axis=2)
                label = np.flip(label, axis=1)
                valid = np.flip(valid, axis=1)

            # Vertical flip
            if torch.rand(1).item() < 0.5:
                image = np.flip(image, axis=1)
                label = np.flip(label, axis=0)
                valid = np.flip(valid, axis=0)

            # Random 90-degree rotation
            k = int(torch.randint(0, 4, (1,)).item())

            image = np.rot90(
                image, k, axes=(1, 2)
            )

            label = np.rot90(
                label, k, axes=(0, 1)
            )

            valid = np.rot90(
                valid, k, axes=(0, 1)
            )

        # Convert NumPy arrays to PyTorch tensors.
        image = torch.from_numpy(
            np.ascontiguousarray(image)
        ).float()

        label = torch.from_numpy(
            np.ascontiguousarray(label)
        ).long()

        valid = torch.from_numpy(
            np.ascontiguousarray(valid)
        ).bool()

        return image, label, valid


def test_dataset():

    torch.manual_seed(42)

    print("=" * 60)
    print("ForestWatch-AI - Dataset loader test")
    print("=" * 60)

    for split in ("train", "val", "test"):

        dataset = ForestDataset(
            split=split,
            augment=(split == "train")
        )

        loader = DataLoader(
            dataset,
            batch_size=4,
            shuffle=False,
            num_workers=0
        )

        print(f"\nSplit: {split}")
        print("Total patches:", len(dataset))

        positive = 0
        negative = 0
        unknown = 0

        for images, labels, valid in loader:

            assert images.shape[1:] == (8, 128, 128)
            assert labels.shape[1:] == (128, 128)
            assert torch.isfinite(images).all()

            assert torch.all(labels[~valid] == 255)

            allowed = (
                (labels == 0) |
                (labels == 1) |
                (labels == 255)
            )

            assert allowed.all()

            invalid = (~valid).unsqueeze(1)
            invalid = invalid.expand_as(images)

            assert torch.all(images[invalid] == 0)

            positive += int((labels == 1).sum())
            negative += int((labels == 0).sum())
            unknown += int((labels == 255).sum())

        print("Positive pixels:", positive)
        print("Negative pixels:", negative)
        print("Unknown pixels:", unknown)
        print("Augmentation:", dataset.augment)
        print("Status: PASS")

    print("\n" + "=" * 60)
    print("RESULT: ALL DATASET LOADER TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    test_dataset()
