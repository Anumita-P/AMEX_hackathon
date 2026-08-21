#!/usr/bin/env python3
"""Run the real pipeline over every curated demo case and print outcomes.
Used for tuning + verification (PIPELINE_FAST=1)."""
import os

os.environ["PIPELINE_FAST"] = "1"

import _common  # noqa: F401
from app import db
from app.services import pipeline

conn = db.connect()
cases = db.q(conn, "SELECT id, demo_key, case_no FROM disputes WHERE curated=1 ORDER BY case_no")
for c in cases:
    # reset any previous pipeline results
    conn.execute("UPDATE disputes SET internal_type=NULL, decision_action=NULL, status='MERCHANT_WINDOW' WHERE id=?", (c["id"],))
    conn.execute("DELETE FROM decisions WHERE dispute_id=?", (c["id"],))
    conn.execute("UPDATE evidence SET ai_analysis_json=NULL, strength=NULL, band=NULL WHERE dispute_id=?", (c["id"],))
    conn.commit()
    out = pipeline.run_pipeline_sync(conn, c["id"])
    d, cls, integ = out["decision"], out["classification"], out["integrity"]
    print(f"{c['case_no']:14} {c['demo_key']:30} {cls['type_code']} conf={cls['confidence']:.2f} "
          f"score={d['score']:+.3f} action={d['action']:22} conf={d['confidence']:.2f} "
          f"integ={integ['suspicion_score']:.2f}{' FLAG' if integ['flag'] else ''} "
          f"refund={d['refund_amount']}")
