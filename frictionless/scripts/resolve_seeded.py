"""Resolve every seeded dispute, so the demo opens on a system that has worked.

Why this exists
---------------
Filing through the API starts resolution automatically (services/jobs.start).
Seeded cases skip that path - they are written straight into the database by
build_db.py - so without this they sit unresolved, and an analyst opening the
dashboard sees a pile of raw complaints. That is precisely the behaviour the
product moved away from: the analyst's queue should be reasoned recommendations
waiting for judgement, not work waiting to be started.

Run after scripts/build_db.py. Takes ~25s per case with the real models.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app import config, db                       # noqa: E402
from app.services import pipeline                # noqa: E402


def main() -> int:
    conn = db.connect(str(config.DB_PATH))
    rows = db.q(conn, "SELECT id, case_no FROM disputes "
                      "WHERE decision_action IS NULL ORDER BY case_no")
    if not rows:
        print("every dispute is already resolved")
        return 0
    print(f"resolving {len(rows)} seeded dispute(s) in AI_MODE={config.AI_MODE}")
    failed = 0
    for r in rows:
        t0 = time.time()
        try:
            out = pipeline.run_pipeline_sync(conn, r["id"])
            d = out["decision"]
            print(f"  {r['case_no']:14} {d['action']:22} "
                  f"score {d['score']:+.3f}  ({time.time() - t0:.1f}s)")
        except Exception as exc:                  # keep going; report at the end
            failed += 1
            print(f"  {r['case_no']:14} FAILED: {type(exc).__name__}: {exc}")
    conn.close()
    print(f"done — {len(rows) - failed} resolved, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
