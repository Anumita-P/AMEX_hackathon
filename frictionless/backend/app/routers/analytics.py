from fastapi import APIRouter, Depends

from .. import config, db
from ..engines import evidence_engine
from ..services import access
from ..services.access import Actor, resolve_actor

router = APIRouter(tags=["analytics"])


def _analyst(actor: Actor = Depends(resolve_actor)) -> Actor:
    # Portfolio analytics expose cross-party operational detail -> analyst-only.
    access.ensure_analyst(actor)
    return actor


def _conn():
    return db.get_db()


_REQ_COUNT_CACHE: dict[str, int] = {}


def _required_count(type_code: str) -> int:
    if type_code not in _REQ_COUNT_CACHE:
        _REQ_COUNT_CACHE[type_code] = len(evidence_engine.required_for(type_code))
    return _REQ_COUNT_CACHE[type_code]


def _completeness_hist(conn) -> list[dict]:
    """Evidence completeness per case = available items / required items for its
    internal type. Bucketed for the dashboard histogram."""
    buckets = {"<50": 0, "50-66": 0, "67-83": 0, "84-99": 0, "100": 0, "pending": 0}
    rows = db.q(conn, """
        SELECT d.internal_type t, COUNT(e.id) avail
        FROM disputes d LEFT JOIN evidence e ON e.dispute_id = d.id
        GROUP BY d.id""")
    for r in rows:
        if not r["t"]:
            buckets["pending"] += 1
            continue
        req = _required_count(r["t"])
        pctv = 100.0 if req == 0 else min(100.0, 100.0 * r["avail"] / req)
        if pctv >= 99.5:
            buckets["100"] += 1
        elif pctv >= 84:
            buckets["84-99"] += 1
        elif pctv >= 67:
            buckets["67-83"] += 1
        elif pctv >= 50:
            buckets["50-66"] += 1
        else:
            buckets["<50"] += 1
    order = ["<50", "50-66", "67-83", "84-99", "100", "pending"]
    return [{"bucket": b, "n": buckets[b]} for b in order]


@router.get("/api/analytics/summary")
def summary(_: Actor = Depends(_analyst)):
    conn = _conn()
    total = db.q1(conn, "SELECT COUNT(*) n FROM disputes")["n"]
    resolved = db.q1(conn, "SELECT COUNT(*) n FROM disputes WHERE decision_action IS NOT NULL")["n"]
    auto = db.q1(conn, "SELECT COUNT(*) n FROM disputes WHERE decision_action IN ('AUTO_APPROVE','AUTO_DENY','REPRESENT')")["n"]
    escalated = db.q1(conn, "SELECT COUNT(*) n FROM disputes WHERE decision_action='ESCALATE_TO_ANALYST'")["n"]
    awaiting_merchant = db.q1(conn, "SELECT COUNT(*) n FROM disputes WHERE status IN ('FILED','CLASSIFIED','EVIDENCE_GATHERED','MERCHANT_WINDOW')")["n"]
    amount_at_risk = db.q1(conn, "SELECT COALESCE(SUM(amount_at_risk),0) s FROM disputes WHERE status NOT IN ('RESOLVED')")["s"]
    avg_minutes = db.q1(conn, "SELECT AVG(resolution_minutes) a FROM disputes WHERE resolution_minutes IS NOT NULL")["a"]
    avg_conf = db.q1(conn, "SELECT AVG(decision_confidence) a FROM disputes WHERE decision_confidence IS NOT NULL")["a"]
    integrity_flags = db.q1(conn, "SELECT COUNT(*) n FROM disputes WHERE integrity_flag=1")["n"]
    merchant_responded = db.q1(conn, "SELECT COUNT(*) n FROM disputes WHERE merchant_responded=1")["n"]
    fb = db.q1(conn, "SELECT COUNT(*) n, COALESCE(AVG(agreement),0) agr FROM feedback")

    # An automated outcome nobody has checked and one an analyst has confirmed
    # are different objects to an operations team. "auto-resolved 20%" was
    # mixing them, so the queue could not answer the question that actually
    # drives the day: what still needs a human?
    AUTO = "('AUTO_APPROVE','AUTO_DENY','REPRESENT')"
    reviewed = db.q1(conn, f"""
        SELECT
          COALESCE(SUM(CASE WHEN a.state='verified'   THEN 1 ELSE 0 END),0) verified,
          COALESCE(SUM(CASE WHEN a.state='superseded' THEN 1 ELSE 0 END),0) superseded,
          COALESCE(SUM(CASE WHEN a.state IS NULL      THEN 1 ELSE 0 END),0) unreviewed
        FROM disputes d
        LEFT JOIN (
          SELECT dispute_id,
                 CASE WHEN SUM(CASE WHEN lower(action_taken) IN ('override','modify')
                                    THEN 1 ELSE 0 END) > 0 THEN 'superseded'
                      WHEN SUM(CASE WHEN lower(action_taken)='accept'
                                    THEN 1 ELSE 0 END) > 0 THEN 'verified' END state
          FROM analyst_actions GROUP BY dispute_id
        ) a ON a.dispute_id = d.id
        WHERE d.decision_action IN {AUTO}""")
    esc_unreviewed = db.q1(conn, """
        SELECT COUNT(*) n FROM disputes d
        WHERE d.decision_action='ESCALATE_TO_ANALYST'
          AND NOT EXISTS (SELECT 1 FROM analyst_actions a WHERE a.dispute_id=d.id)""")["n"]

    return {
        "synthetic_data": True,
        # Every number on this dashboard is a SQL aggregate over the rows below
        # - none of it is illustrative. What it is NOT is production data, and
        # the proportions matter for reading any of it: a rate computed over
        # 10,000 generated cases describes the generator as much as the engine.
        "population": {
            "synthetic": db.q1(conn, "SELECT COUNT(*) n FROM disputes "
                                     "WHERE demo_key='synthetic'")["n"],
            "curated": db.q1(conn, "SELECT COUNT(*) n FROM disputes "
                                   "WHERE curated=1")["n"],
            "filed_in_app": db.q1(conn, "SELECT COUNT(*) n FROM disputes WHERE "
                                        "curated=0 AND (demo_key IS NULL OR "
                                        "demo_key!='synthetic')")["n"],
        },
        "total_disputes": total,
        "decided": resolved,
        "auto_resolved": auto,
        "auto_resolution_rate": round(auto / resolved, 3) if resolved else 0,
        "escalated": escalated,
        "escalation_rate": round(escalated / resolved, 3) if resolved else 0,
        "awaiting_merchant": awaiting_merchant,
        "amount_at_risk_inr": round(amount_at_risk),
        "avg_resolution_minutes": round(avg_minutes) if avg_minutes else None,
        "avg_confidence": round(avg_conf, 2) if avg_conf else None,
        "integrity_flags": integrity_flags,
        "merchant_response_rate": round(merchant_responded / total, 3) if total else 0,
        "feedback_records": fb["n"],
        "analyst_agreement_rate": round(fb["agr"], 3),
        "analyst_hours_saved_est": round(auto * 22 / 60),
        # The three buckets the queue is actually worked from.
        "auto_verified": reviewed["verified"],
        "auto_superseded": reviewed["superseded"],
        "auto_unreviewed": reviewed["unreviewed"],
        "escalated_unreviewed": esc_unreviewed,
        "note": "Synthetic prototype data - figures demonstrate the mechanism, not real performance.",
    }


@router.get("/api/analytics/distributions")
def distributions(_: Actor = Depends(_analyst)):
    conn = _conn()
    return {
        "synthetic_data": True,
        "by_action": db.q(conn, "SELECT COALESCE(decision_action,'PENDING') action, COUNT(*) n FROM disputes GROUP BY 1 ORDER BY n DESC"),
        "by_category": db.q(conn, "SELECT substr(internal_type,1,2) category, COUNT(*) n FROM disputes WHERE internal_type IS NOT NULL GROUP BY 1 ORDER BY n DESC"),
        "by_type": db.q(conn, "SELECT internal_type, COUNT(*) n FROM disputes WHERE internal_type IS NOT NULL GROUP BY 1 ORDER BY n DESC LIMIT 12"),
        "confidence_hist": db.q(conn, """
            SELECT CASE
              WHEN decision_confidence IS NULL THEN 'pending'
              WHEN decision_confidence < 0.5 THEN '<50'
              WHEN decision_confidence < 0.6 THEN '50-60'
              WHEN decision_confidence < 0.7 THEN '60-70'
              WHEN decision_confidence < 0.8 THEN '70-80'
              WHEN decision_confidence < 0.9 THEN '80-90' ELSE '90+' END bucket,
              COUNT(*) n FROM disputes GROUP BY 1"""),
        "integrity": db.q(conn, "SELECT integrity_flag flag, COUNT(*) n FROM disputes GROUP BY 1"),
        "integrity_suspicion_hist": db.q(conn, """
            SELECT CASE
              WHEN integrity_score IS NULL THEN 'pending'
              WHEN integrity_score < 0.1 THEN '0-10'
              WHEN integrity_score < 0.2 THEN '10-20'
              WHEN integrity_score < 0.3 THEN '20-30'
              WHEN integrity_score < 0.4 THEN '30-40'
              WHEN integrity_score < 0.5 THEN '40-50' ELSE '50+ (flag)' END bucket,
              COUNT(*) n FROM disputes GROUP BY 1"""),
        "completeness_hist": _completeness_hist(conn),
        "resolution_time": db.q(conn, """
            SELECT CASE WHEN resolution_minutes < 60 THEN 'under 1h'
                        WHEN resolution_minutes < 1440 THEN 'same day'
                        WHEN resolution_minutes < 10080 THEN 'this week' ELSE 'over a week' END bucket,
                   COUNT(*) n FROM disputes WHERE resolution_minutes IS NOT NULL GROUP BY 1"""),
    }


@router.get("/api/analytics/trend")
def trend(_: Actor = Depends(_analyst)):
    conn = _conn()
    return {"synthetic_data": True,
            "daily": db.q(conn, """SELECT substr(filed_at,1,10) day, COUNT(*) n,
                    SUM(CASE WHEN decision_action IN ('AUTO_APPROVE','AUTO_DENY','REPRESENT') THEN 1 ELSE 0 END) auto
                    FROM disputes GROUP BY 1 ORDER BY 1 DESC LIMIT 30""")}
