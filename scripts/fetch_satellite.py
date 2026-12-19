
"""
ForestWatch-AI - Automatic Sentinel-2 Retrieval
Global Explorer satellite data acquisition.
"""

from pathlib import Path
from datetime import date
from io import BytesIO

import requests
import numpy as np
import rasterio
from rasterio.io import MemoryFile
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from satellite_api import get_access_token, PROCESS_URL, SatelliteAPIError


ROOT = Path(__file__).resolve().parent.parent

EVALSCRIPT = """
//VERSION=3

function setup() {
    return {
        input: [{
            bands: [
                "B02", "B03", "B04", "B08",
                "SCL", "dataMask"
            ]
        }],
        output: {
            bands: 6,
            sampleType: "FLOAT32"
        }
    };
}

function evaluatePixel(s) {
    return [
        s.B02,
        s.B03,
        s.B04,
        s.B08,
        s.SCL,
        s.dataMask
    ];
}
"""


def fetch_satellite(
    bbox,
    start_date,
    end_date,
    width=512,
    height=512,
    token=None
):

    west, south, east, north = map(float, bbox)

    if not (
        -180 <= west < east <= 180
        and -85 <= south < north <= 85
    ):
        raise ValueError("Invalid geographic boundary.")

    start = date.fromisoformat(str(start_date))
    end = date.fromisoformat(str(end_date))

    if start > end or end > date.today():
        raise ValueError("Invalid observation dates.")

    if (end - start).days > 90:
        raise ValueError("Maximum date window is 90 days.")

    if not (1 <= width <= 1024 and 1 <= height <= 1024):
        raise ValueError("Invalid output dimensions.")

    if east - west > 0.2 or north - south > 0.2:
        raise ValueError("Study area is too large.")

    if token is None:
        token = get_access_token()

    payload = {
        "input": {
            "bounds": {
                "bbox": [west, south, east, north],
                "properties": {
                    "crs": (
                        "http://www.opengis.net"
                        "/def/crs/OGC/1.3/CRS84"
                    )
                }
            },
            "data": [
                {
                    "type": "sentinel-2-l2a",
                    "dataFilter": {
                        "timeRange": {
                            "from": f"{start}T00:00:00Z",
                            "to": f"{end}T23:59:59Z"
                        },
                        "maxCloudCoverage": 40,
                        "mosaickingOrder": "leastCC"
                    },
                    "processing": {
                        "upsampling": "NEAREST",
                        "downsampling": "NEAREST"
                    }
                }
            ]
        },
        "output": {
            "width": width,
            "height": height,
            "responses": [
                {
                    "identifier": "default",
                    "format": {
                        "type": "image/tiff"
                    }
                }
            ]
        },
        "evalscript": EVALSCRIPT
    }

    response = requests.post(
        PROCESS_URL,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "image/tiff"
        },
        json=payload,
        timeout=(15, 120)
    )

    if response.status_code != 200:
        if response.status_code == 429:
            raise SatelliteAPIError("Copernicus request limit reached. Wait for the quota or rate limit to reset.")
        if response.status_code in (401, 403):
            raise SatelliteAPIError("Copernicus did not authorize the satellite request. Check account access and credentials.")
        raise SatelliteAPIError(f"Satellite service returned HTTP {response.status_code}. Try a different observation window or retry later.")

    with MemoryFile(response.content) as memory:
        with memory.open() as dataset:

            if dataset.count != 6:
                raise ValueError(
                    "Expected six satellite bands."
                )

            if dataset.width != width or dataset.height != height:
                raise SatelliteAPIError("Unexpected satellite image dimensions.")
            data = dataset.read()
            profile = dataset.profile.copy()

    return data, profile


def valid_pixels(data):

    spectral_valid = np.isfinite(
        data[:4]
    ).all(axis=0)

    scl = data[4]
    data_mask = data[5]

    clear = np.isin(scl, [4, 5])

    return (
        spectral_valid
        & clear
        & (data_mask == 1)
    )


def create_rgb(data):

    rgb = np.stack(
        [data[2], data[1], data[0]],
        axis=-1
    )

    rgb = np.nan_to_num(rgb)

    return np.clip(rgb * 3.5, 0, 1)


def test_download():

    print("=" * 60)
    print("GLOBAL EXPLORER - FIRST SATELLITE REQUEST")
    print("=" * 60)

    # Small test region near Munnar, Kerala
    bbox = [
        77.00,
        10.04,
        77.05,
        10.09
    ]

    start_date = "2026-01-01"
    end_date = "2026-01-31"

    print("Location: Munnar region, Kerala, India")
    print(f"Observation window: {start_date} to {end_date}")
    print("Requesting Sentinel-2 imagery...")

    data, profile = fetch_satellite(
        bbox,
        start_date,
        end_date
    )

    print("[PASS] Satellite imagery received")
    print(f"Array shape: {data.shape}")
    print(f"CRS: {profile['crs']}")

    valid = valid_pixels(data)

    valid_count = int(valid.sum())
    valid_percentage = 100 * valid.mean()

    print(f"Total pixels: {valid.size:,}")
    print(f"Valid pixels: {valid_count:,}")
    print(f"Valid coverage: {valid_percentage:.2f}%")

    if valid_count == 0:
        raise RuntimeError(
            "No clear land pixels available. "
            "Try another date window."
        )

    output_dir = ROOT / "data" / "global_cache"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "munnar_test.tif"

    with rasterio.open(
        output_file,
        "w",
        **profile
    ) as dataset:
        dataset.write(data)

    figure_dir = ROOT / "outputs"
    figure_dir.mkdir(parents=True, exist_ok=True)

    figure_path = (
        figure_dir / "global_satellite_test.png"
    )

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.imshow(create_rgb(data))
    ax.set_title(
        "Sentinel-2 | Munnar Region, Kerala\n"
        "January 2026 observation window"
    )
    ax.axis("off")

    fig.savefig(
        figure_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"GeoTIFF saved: {output_file.name}")
    print(f"Visualization saved: {figure_path.name}")
    print("=" * 60)
    print("RESULT: SATELLITE RETRIEVAL PASSED")
    print("=" * 60)


if __name__ == "__main__":
    test_download()

