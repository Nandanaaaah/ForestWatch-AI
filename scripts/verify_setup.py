"""
ForestWatch AI - Day 1 setup verification.

Checks that Python and the Day 1 libraries work, including a real
GeoTIFF write/read test with Rasterio. Run from the project root.
"""

import sys
from pathlib import Path

# Matplotlib must use a non-GUI backend so the script runs anywhere.
import matplotlib
matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_FILE = PROJECT_ROOT / "outputs" / "day1_test.png"

failures = []  # collects names of anything that fails


def report(name, ok, detail=""):
    """Print a PASS/FAIL line and remember failures."""
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        failures.append(name)


def check_python():
    v = sys.version_info
    ok = (3, 9) <= (v.major, v.minor) <= (3, 13)
    report("Python version", ok, f"({v.major}.{v.minor}.{v.micro}) - need 3.9 to 3.13")


def check_numpy():
    try:
        import numpy as np
        # Tiny NDVI-style calculation to prove NumPy works.
        nir = np.array([0.8, 0.6], dtype="float32")
        red = np.array([0.1, 0.3], dtype="float32")
        ndvi = (nir - red) / (nir + red)
        report("NumPy", ndvi.shape == (2,), f"v{np.__version__}, sample NDVI={ndvi.round(2)}")
    except Exception as e:
        report("NumPy", False, str(e))


def check_rasterio():
    try:
        import numpy as np
        import rasterio
        from rasterio.io import MemoryFile
        from rasterio.transform import from_origin

        # Create a small 10x10 GeoTIFF in memory (no file left on disk).
        data = np.random.rand(10, 10).astype("float32")
        profile = {
            "driver": "GTiff", "height": 10, "width": 10, "count": 1,
            "dtype": "float32", "crs": "EPSG:32643",
            "transform": from_origin(500000, 1200000, 10, 10),  # 10 m pixels
        }
        with MemoryFile() as mem:
            with mem.open(**profile) as dst:
                dst.write(data, 1)
            with mem.open() as src:
                back = src.read(1)
                ok = np.allclose(data, back) and src.res == (10.0, 10.0)
        report("Rasterio", ok, f"v{rasterio.__version__}, GeoTIFF write/read OK")
    except Exception as e:
        report("Rasterio", False, str(e))


def check_matplotlib():
    try:
        import matplotlib.pyplot as plt
        import numpy as np

        OUTPUT_FILE.parent.mkdir(exist_ok=True)
        fig, ax = plt.subplots(figsize=(4, 3))
        im = ax.imshow(np.random.rand(20, 20), cmap="RdYlGn", vmin=0, vmax=1)
        fig.colorbar(im, ax=ax, label="Fake test values")
        ax.set_title("ForestWatch AI - Day 1 test")
        fig.savefig(OUTPUT_FILE, dpi=100)
        plt.close(fig)
        report("Matplotlib", OUTPUT_FILE.exists(), f"v{matplotlib.__version__}, saved {OUTPUT_FILE.name}")
    except Exception as e:
        report("Matplotlib", False, str(e))


def check_future_libs():
    """Informational only: these are installed on later days."""
    for lib in ["torch", "streamlit", "folium"]:
        try:
            __import__(lib)
            print(f"[INFO] {lib} already installed")
        except ImportError:
            print(f"[INFO] {lib} not installed yet (expected)")


if __name__ == "__main__":
    print("=== ForestWatch AI: Day 1 Verification ===")
    check_python()
    check_numpy()
    check_rasterio()
    check_matplotlib()
    check_future_libs()
    print("==========================================")
    if failures:
        print("RESULT: FAILED ->", ", ".join(failures))
        sys.exit(1)
    print("RESULT: ALL DAY 1 CHECKS PASSED")