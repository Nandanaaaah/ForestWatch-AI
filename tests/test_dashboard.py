"""Smoke-test every Streamlit page using the checked-in archive database."""
from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


class DashboardTests(unittest.TestCase):
    def test_password_and_mocked_analysis(self):
        from test_global_explorer import fixture
        from global_analysis import analyze_change
        b, a, p = fixture()
        result = analyze_change(b, a, p, p)
        with patch.dict("os.environ", {"GLOBAL_EXPLORER_PASSWORD": "offline-test-password"}):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
            app.radio(key="main_navigation").set_value("Explore").run()
            next(x for x in app.text_input if x.label == "Research access password").set_value("incorrect")
            next(x for x in app.button if x.label == "Unlock live analysis").click().run()
            self.assertTrue(any("Incorrect" in error.value for error in app.error))
            next(x for x in app.text_input if x.label == "Research access password").set_value("offline-test-password")
            next(x for x in app.button if x.label == "Unlock live analysis").click().run()
            self.assertFalse(next(x for x in app.button if x.label == "Analyse selected region").disabled)
            with patch("dashboard.global_explorer.cached_analysis", return_value=result):
                next(x for x in app.button if x.label == "Analyse selected region").click().run(timeout=60)
            self.assertEqual(len(app.exception),0)
            self.assertEqual(len(app.error),0)
            self.assertTrue(any(m.label == "Candidate hotspots" for m in app.metric))
            next(x for x in app.button if x.label == "Lock live analysis").click().run()
            self.assertTrue(next(x for x in app.button if x.label == "Analyse selected region").disabled)

    def test_all_pages(self):
        with patch.dict("os.environ", {"GLOBAL_EXPLORER_PASSWORD": "offline-test-password"}):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
            for page in ["Home", "Explore", "Imagery", "Hotspots", "Analytics", "Reports"]:
                with self.subTest(page=page):
                    app.radio(key="main_navigation").set_value(page).run(timeout=60)
                    self.assertEqual(len(app.exception),0)
                    self.assertEqual(len(app.error),0)
                    if page == "Explore":
                        self.assertTrue(any(b.disabled for b in app.button if b.label=="Analyse selected region"))


if __name__=="__main__":
    unittest.main()
