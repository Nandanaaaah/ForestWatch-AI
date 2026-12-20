"""Smoke-test the dashboard with offline, synthetic satellite data."""
from pathlib import Path
import unittest
from unittest.mock import patch
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


class DashboardTests(unittest.TestCase):
    def test_public_mocked_analysis(self):
        from test_global_explorer import fixture
        from global_analysis import analyze_change
        b, a, p = fixture()
        result = analyze_change(b, a, p, p)
        with patch("dashboard.global_explorer.credentials_ready", return_value=True), \
             patch("dashboard.global_explorer.remaining", return_value=10):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
            app.radio(key="main_navigation").set_value("Explore").run()
            self.assertFalse(next(x for x in app.button if x.label == "Analyse selected region").disabled)
            self.assertFalse(any("password" in x.label.lower() for x in app.text_input))
            with patch("dashboard.global_explorer.cached_analysis", return_value=result):
                next(x for x in app.button if x.label == "Analyse selected region").click().run(timeout=60)
            self.assertEqual(len(app.exception),0)
            self.assertEqual(len(app.error),0)
            self.assertTrue(any(m.label == "Candidate hotspots" for m in app.metric))

    def test_cached_repeat_only_consumes_one_attempt(self):
        from test_global_explorer import fixture
        from global_analysis import analyze_change
        from dashboard.global_explorer import cached_analysis, service_limits
        b, a, p = fixture()
        result = analyze_change(b, a, p, p)
        cached_analysis.clear()
        service_limits.clear()
        try:
            with patch("dashboard.global_explorer.credentials_ready", return_value=True), \
                 patch("dashboard.global_explorer.load_credentials", return_value=("fake-id", "fake-secret")), \
                 patch("dashboard.global_explorer.reserve", return_value=9) as booking, \
                 patch("dashboard.global_explorer.remaining", return_value=9), \
                 patch("dashboard.global_explorer.run_global_analysis", return_value=result) as run:
                app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
                app.radio(key="main_navigation").set_value("Explore").run()
                for _ in range(2):
                    next(b for b in app.button if b.label == "Analyse selected region").click().run(timeout=60)
                    self.assertEqual(len(app.error), 0)
                self.assertEqual(booking.call_count, 1)
                self.assertEqual(run.call_count, 1)
                self.assertEqual(app.session_state.quota_attempts, 1)
        finally:
            cached_analysis.clear()
            service_limits.clear()

    def test_all_pages_and_unconfigured_api(self):
        with patch("dashboard.global_explorer.credentials_ready", return_value=False):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
            for page in ["Home", "Explore", "Imagery", "Hotspots", "Analytics", "Reports"]:
                with self.subTest(page=page):
                    app.radio(key="main_navigation").set_value(page).run(timeout=60)
                    self.assertEqual(len(app.exception),0)
                    self.assertEqual(len(app.error),0)
                    if page == "Explore":
                        self.assertTrue(next(b for b in app.button if b.label=="Analyse selected region").disabled)
                        self.assertTrue(any(b.label=="Open published observations" for b in app.button))


if __name__=="__main__":
    unittest.main()
