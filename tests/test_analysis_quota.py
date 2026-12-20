"""No-network tests for the shared atomic quota."""
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analysis_quota import QuotaExceeded, reserve, remaining


class QuotaTests(unittest.TestCase):
    def test_daily_limit_and_reset(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "usage.sqlite"
            self.assertEqual(remaining(path, "2026-12-20", 2), 2)
            self.assertEqual(reserve(path, "2026-12-20", 2), 1)
            self.assertEqual(reserve(path, "2026-12-20", 2), 0)
            with self.assertRaises(QuotaExceeded):
                reserve(path, "2026-12-20", 2)
            self.assertEqual(remaining(path, "2026-12-20", 2), 0)
            self.assertEqual(remaining(path, "2026-12-21", 2), 2)

    def test_parallel_requests_cannot_exceed_budget(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "usage.sqlite"
            def attempt(_):
                try:
                    reserve(path, "2026-12-20", 4)
                    return True
                except QuotaExceeded:
                    return False
            with ThreadPoolExecutor(8) as pool:
                results = list(pool.map(attempt, range(20)))
            self.assertEqual(sum(results), 4)
            self.assertEqual(remaining(path, "2026-12-20", 4), 0)


if __name__ == "__main__":
    unittest.main()
