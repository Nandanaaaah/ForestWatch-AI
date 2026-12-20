"""Shared, conservative usage budget for public satellite comparisons.

The SQLite ledger survives normal reruns and process restarts on the same
filesystem. A replaced deployment volume can reset it; provider-side quotas
remain authoritative. Reserve attempts (including failed requests), not just
successful results. No personal identifiers or secrets are recorded.
"""
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from contextlib import closing

DAILY_LIMIT = 10
SESSION_LIMIT = 3
COOLDOWN_SECONDS = 20
QUOTA_PATH = Path(__file__).resolve().parent.parent / "data" / "global_cache" / "usage.sqlite"


class QuotaExceeded(RuntimeError):
    pass


def utc_day():
    return datetime.now(timezone.utc).date().isoformat()


def _connect(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.execute("CREATE TABLE IF NOT EXISTS usage (day TEXT PRIMARY KEY, attempts INTEGER NOT NULL CHECK(attempts >= 0))")
    db.commit()
    return db


def remaining(path=QUOTA_PATH, day=None, limit=DAILY_LIMIT):
    day = day or utc_day()
    with closing(_connect(path)) as db:
        row = db.execute("SELECT attempts FROM usage WHERE day = ?", (day,)).fetchone()
        return max(0, limit - (row[0] if row else 0))


def reserve(path=QUOTA_PATH, day=None, limit=DAILY_LIMIT):
    """Atomically consume one uncached comparison from the shared daily budget."""
    day = day or utc_day()
    with closing(_connect(path)) as db:
        with db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT attempts FROM usage WHERE day = ?", (day,)).fetchone()
            used = row[0] if row else 0
            if used >= limit:
                raise QuotaExceeded("Today's shared analysis allowance is used up. Try tomorrow (UTC) or repeat an available cached comparison.")
            db.execute(
                "INSERT INTO usage(day, attempts) VALUES (?, 1) "
                "ON CONFLICT(day) DO UPDATE SET attempts = attempts + 1", (day,)
            )
            db.execute("DELETE FROM usage WHERE day < date(?, '-40 days')", (day,))
            return limit - used - 1
