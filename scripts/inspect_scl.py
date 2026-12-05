
import rasterio
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

for year in [2019, 2026]:

    folder = ROOT / "data" / "raw" / str(year)
    path = next(folder.glob("*Scene*.tiff"))

    with rasterio.open(path) as src:
        image = src.read()

    pixels = image[:3].reshape(3, -1).T

    colors, counts = np.unique(
        pixels, axis=0, return_counts=True
    )

    print(f"\n===== {year} =====")
    print(f"Total pixels: {len(pixels)}")

    for color, count in zip(colors, counts):
        percentage = count / len(pixels) * 100

        print(
            f"RGB: {color.round(6)} | "
            f"Pixels: {count} | "
            f"Coverage: {percentage:.4f}%"
        )
