"""State-transition validity + the ground-truth isolation guarantee."""
import inspect

from app import db
from app.engines import (classifier, network_mapping, evidence_engine, scoring,
                         integrity, decision, burden, reasoning, fairness)
from app.services import pipeline, actions

LEGAL = {
    "FILED": {"CLASSIFIED"},
    "MERCHANT_WINDOW": {"CLASSIFIED"},
    "CLASSIFIED": {"EVIDENCE_GATHERED"},
    "EVIDENCE_GATHERED": {"DECIDED", "REQUESTED_EVIDENCE", "ESCALATED"},
    "REQUESTED_EVIDENCE": {"DECIDED", "ESCALATED", "RESOLVED"},
    "ESCALATED": {"RESOLVED"},
    "DECIDED": {"RESOLVED"},
    "RESOLVED": set(),
}


def test_pipeline_status_transitions_legal(conn):
    row = db.q1(conn, "SELECT id FROM disputes WHERE demo_key='priya-duplicate-charge'")
    conn.execute("UPDATE disputes SET status='MERCHANT_WINDOW', decision_action=NULL WHERE id=?", (row["id"],))
    conn.execute("DELETE FROM decisions WHERE dispute_id=?", (row["id"],))
    conn.commit()
    seen = ["MERCHANT_WINDOW"]

    def watch(_evt):
        s = db.q1(conn, "SELECT status FROM disputes WHERE id=?", (row["id"],))["status"]
        if s != seen[-1]:
            seen.append(s)

    pipeline.run_pipeline_sync(conn, row["id"], emit=watch)
    for a, b in zip(seen, seen[1:]):
        assert b in LEGAL[a], f"illegal transition {a} -> {b}"


def test_analyst_override_state_transition(conn):
    row = db.q1(conn, "SELECT id FROM disputes WHERE demo_key='rohan-ambiguous-case'")
    conn.execute("UPDATE disputes SET status='ESCALATED', decision_action='ESCALATE_TO_ANALYST' WHERE id=?",
                 (row["id"],))
    conn.commit()
    actions.analyst_action(conn, row["id"], "analyst.test", "override", "AUTO_APPROVE", "test reason")
    assert db.q1(conn, "SELECT status FROM disputes WHERE id=?", (row["id"],))["status"] == "RESOLVED"


def test_ground_truth_never_read_by_engines():
    """The decision path must never query the ground_truth table."""
    modules = [classifier, network_mapping, evidence_engine, scoring, integrity,
               decision, burden, reasoning, fairness, pipeline, actions]
    for mod in modules:
        src = inspect.getsource(mod)
        assert "ground_truth" not in src, f"{mod.__name__} touches ground_truth"


def test_invalid_analyst_action_rejected(conn):
    row = db.q1(conn, "SELECT id FROM disputes WHERE demo_key='rahul-damaged-laptop'")
    try:
        actions.analyst_action(conn, row["id"], "a", "not-a-real-action", None, None)
        raise AssertionError("should have raised")
    except ValueError:
        pass
