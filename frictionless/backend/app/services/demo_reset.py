"""Restore one curated demo case to the state it was seeded in.

Why a demo needs this
---------------------
The curated cases are the demonstration. Their ground-truth outcomes are the
product's headline claim, and every one of them is *stateful*: filing a merchant
response adds evidence, an analyst override rewrites the action, re-running the
pipeline overwrites the stored analysis. So a demo case is only pristine once,
and every rehearsal degrades the thing being rehearsed.

That is not hypothetical. ``scripts/run_e2e.py`` asserts Rahul's outcome in step
3 and then, in step 4, posts a merchant response attaching a QC record to that
same case - so the second run of the E2E asserts against a case the first run
changed. It passed anyway for a while, because the added evidence was filed
under a name the scorer did not resolve; once alias resolution was fixed the
scorer could finally see it and the assertion started failing. The mutation had
been there all along, invisible.

Reset makes a curated case reproducible: evidence, decision, audit trail and
notifications go back to what ``build_db`` seeded, so a demo can be run twice
and an end-to-end test can assert the same thing every time.

Only curated cases. A real dispute is a record of something that happened and
this must never be able to erase one.
"""
from __future__ import annotations

import json
import uuid

from .. import config, db


def _seed_for(demo_key: str) -> dict | None:
    src = config.DATA_DIR / "curated_cases.json"
    try:
        payload = json.loads(src.read_text(encoding="utf-8"))
    except Exception:
        return None
    for case in payload.get("cases", []):
        if case.get("demo_key") == demo_key:
            return case
    return None


def reset(conn, demo_key: str) -> dict:
    """Put one curated case back to its seeded state. Returns what happened."""
    dispute = db.q1(conn, "SELECT * FROM disputes WHERE demo_key=? AND curated=1",
                    (demo_key,))
    if not dispute:
        return {"reset": False, "reason": f"no curated case with demo_key {demo_key!r}"}
    seed = _seed_for(demo_key)
    if not seed:
        return {"reset": False, "reason": f"{demo_key!r} is not in curated_cases.json"}

    did = dispute["id"]

    # Everything a run of the pipeline or a party action can add.
    conn.execute("DELETE FROM evidence WHERE dispute_id=?", (did,))
    for table, column in (("audit_events", "entity_id"),
                          ("notifications", "dispute_id"),
                          ("merchant_responses", "dispute_id"),
                          ("analyst_actions", "dispute_id")):
        try:
            conn.execute(f"DELETE FROM {table} WHERE {column}=?", (did,))
        except Exception:
            pass          # a table this build does not have is not an error

    # Re-seed the evidence exactly as build_db.load_curated writes it.
    for ev in seed.get("evidence", []):
        conn.execute(
            "INSERT INTO evidence (id, dispute_id, item, kind, source, title, "
            "asset_path, data_json, verified, acquired_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (f"EV-{uuid.uuid4().hex[:10]}", did, ev["item"], ev["kind"], ev["source"],
             ev["title"], ev.get("asset_path"), db.jdumps(ev.get("data", {})),
             ev.get("verified", 0), seed["filed_at"]))

    # Clear everything the engine wrote, including the clock anchors - a reset
    # case has not been asked for anything yet, so its windows have not started.
    # Cleared by name from the live schema rather than a fixed list: a column
    # this build does not have would otherwise fail the whole reset.
    engine_written = [
        "internal_type", "classification_confidence", "classification_model",
        "reason_code", "integrity_score", "integrity_flag", "integrity_reasons",
        "decision_score", "decision_action", "decision_confidence",
        "explanation", "explanation_facts", "refund_amount", "burden",
        "resolution_minutes", "merchant_responded",
    ]
    present = {row[1] for row in conn.execute("PRAGMA table_info(disputes)")}
    nulled = [c for c in engine_written if c in present]
    sets = ", ".join(f"{c}=NULL" for c in nulled)
    conn.execute(
        f"UPDATE disputes SET status=?, ctx_json=?{', ' + sets if sets else ''} "
        "WHERE id=?",
        (seed["status"], db.jdumps(seed["ctx"]), did))
    conn.commit()
    return {"reset": True, "dispute_id": did, "demo_key": demo_key,
            "evidence_restored": len(seed.get("evidence", []))}


def reset_all(conn) -> dict:
    src = config.DATA_DIR / "curated_cases.json"
    try:
        payload = json.loads(src.read_text(encoding="utf-8"))
    except Exception:
        return {"reset": 0, "cases": []}
    done = [reset(conn, c["demo_key"]) for c in payload.get("cases", [])]
    return {"reset": sum(1 for d in done if d.get("reset")), "cases": done}
