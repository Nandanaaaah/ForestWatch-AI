"""Offline tests for the live workflow; no Copernicus credentials or requests required."""
import sys
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
from rasterio.crs import CRS
from rasterio.transform import from_bounds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from dashboard.global_explorer import normalize_query, validate_selection, make_geojson, make_report
from global_analysis import analyze_change, run_global_analysis
from satellite_api import SatelliteAPIError
from fetch_satellite import fetch_satellite


def fixture():
    # Synthetic, deliberately known greenness decrease in a 12-pixel cluster.
    profile = dict(crs=CRS.from_epsg(4326), transform=from_bounds(77, 10, 77.01, 10.01, 16, 16),
                   width=16, height=16)
    before = np.ones((6, 16, 16), dtype=np.float32)
    before[0:3] = .05
    before[3] = .35
    before[4] = 4
    after = before.copy()
    after[2, 3:6, 5:9] = .22
    after[3, 3:6, 5:9] = .25
    after[4, 0, 0] = 9  # cloud: must be excluded
    return before, after, profile


class GlobalTests(unittest.TestCase):
    def test_search_normalization(self):
        self.assertEqual(normalize_query("  wAyAnAd  "), "wayanad")
        self.assertEqual(normalize_query("New   Delhi"), "new delhi")

    def test_validation(self):
        periods = (date(2019,1,1), date(2019,1,31), date(2020,1,1), date(2020,1,31))
        validate_selection([77, 10, 77.05, 10.05], periods)
        for invalid in ([77,10,78,11], [77,10,77,10], [float("nan"),10,77,10.1]):
            with self.assertRaises(ValueError):
                validate_selection(invalid, periods)
        with self.assertRaises(ValueError):
            validate_selection([77,10,77.05,10.05], periods[::-1])

    def test_change_geodesic_area_and_cloud_mask(self):
        b,a,p = fixture()
        r = analyze_change(b,a,p,p)
        s=r["statistics"]
        self.assertEqual(s["hotspot_count"],1)
        self.assertEqual(r["hotspots"][0]["pixels"],12)
        self.assertEqual(int(r["comparable_mask"].sum()),255)
        self.assertGreater(s["candidate_loss_ha"],0)
        self.assertAlmostEqual(s["candidate_loss_ha"], r["hotspots"][0]["area_ha"], places=8)
        self.assertAlmostEqual(s["vegetation_loss_ha"]+s["vegetation_gain_ha"]+
                               s["stable_area_ha"], s["comparable_area_km2"]*100,places=7)
        self.assertFalse(s["independently_confirmed"])
        geo=make_geojson(r["hotspots"])
        f=geo["features"][0]
        self.assertEqual(f["geometry"]["coordinates"],[r["hotspots"][0]["longitude"],r["hotspots"][0]["latitude"]])
        self.assertFalse(make_report(r,{})["independent_confirmation"])

    def test_no_comparable_pixels(self):
        b,a,p=fixture()
        a[4]=9
        with self.assertRaisesRegex(ValueError,"No comparable"):
            analyze_change(b,a,p,p)

    def test_different_grid_rejected(self):
        b,a,p=fixture()
        with self.assertRaisesRegex(ValueError,"grid mismatch"):
            analyze_change(b,a,p,{**p,"width":17})

    def test_run_workflow_mocked_service(self):
        b,a,p=fixture()
        with patch("global_analysis.get_access_token",return_value="test-token"), \
             patch("global_analysis.fetch_satellite",side_effect=[(b,p),(a,p)]) as fetch:
            r=run_global_analysis([77,10,77.01,10.01],"2019-01-01","2019-01-31","2020-01-01","2020-01-31",16,16)
        self.assertEqual(fetch.call_count,2)
        self.assertEqual(r["statistics"]["hotspot_count"],1)

    def test_quota_error_is_safe(self):
        with patch("fetch_satellite.requests.post") as post:
            post.return_value.status_code=429
            with self.assertRaisesRegex(SatelliteAPIError,"limit reached"):
                fetch_satellite([77,10,77.01,10.01],"2020-01-01","2020-01-31",16,16,token="test-token")


if __name__=="__main__":
    unittest.main()
