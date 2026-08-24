from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from .. import db
from ..services import actions, store
from ..services import access
from ..services.access import Actor, resolve_actor
from ..engines import fairness, evidence_engine, scoring, integrity as integrity_engine

router = APIRouter(tags=["analyst"])


class EvidenceRequestIn(BaseModel):
    analyst: str = "analyst.demo"
    card_member: list[str] = []
    merchant: list[str] = []
    note: str | None = None


class AnalystActionIn(BaseModel):
    analyst: str = "analyst.demo"
    action: str                      # accept | modify | override | request_more_evidence | escalate
    new_action: str | None = None
    reason: str | None = None


@router.post("/api/cases/{case_id}/analyst-action")
def analyst_action(case_id: str, body: AnalystActionIn,
                   actor: Actor = Depends(resolve_actor)):
    # Only analysts may accept/modify/override decisions.
    access.ensure_analyst(actor)
    conn = db.get_db()
    try:
        return actions.analyst_action(conn, case_id, body.analyst, body.action,
                                      body.new_action, body.reason)
    except actions.ConflictError as exc:
        raise HTTPException(409, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@router.get("/api/evidence-vocabulary")
def evidence_vocabulary(actor: Actor = Depends(resolve_actor)):
    """Every item an analyst is allowed to ask for, so the UI can offer a list.

    Free text is not accepted by the request endpoint. An analyst who types
    "the QC thing" has named nothing the portals can render, the gate can
    check, or the scorer can consume.
    """
    access.ensure_analyst(actor)
    from ..services import evidence_requests
    return {"items": sorted(evidence_requests.vocabulary())}


@router.post("/api/cases/{case_id}/request-evidence")
def request_evidence(case_id: str, body: EvidenceRequestIn,
                     actor: Actor = Depends(resolve_actor)):
    """Ask a party for named evidence, and give them a window to produce it.

    Distinct from analyst-action `request_more_evidence`, which records a
    verdict on the AI's recommendation. This one is the ask itself: it reopens
    the case for upload, starts a fresh window for each party named, and
    notifies them with the item names.
    """
    access.ensure_analyst(actor)
    conn = db.get_db()
    dispute = db.q1(conn, "SELECT id FROM disputes WHERE id=?", (case_id,))
    if not dispute:
        raise HTTPException(404, "unknown dispute")
    from ..services import evidence_requests
    try:
        return evidence_requests.open_request(
            conn, case_id,
            {"card_member": body.card_member, "merchant": body.merchant},
            by=f"analyst:{body.analyst}", note=body.note)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@router.get("/api/feedback")
def feedback_loop(limit: int = 12, actor: Actor = Depends(resolve_actor)):
    """The learning loop: AI recommendation vs analyst final decision.
    Analyst-only (internal review data)."""
    access.ensure_analyst(actor)
    conn = db.get_db()
    rows = db.q(conn, """
        SELECT f.id, f.dispute_id, f.ai_action, f.analyst_action, f.agreement, f.created_at,
               d.case_no, a.reason, a.analyst
        FROM feedback f
        JOIN disputes d ON d.id = f.dispute_id
        LEFT JOIN analyst_actions a ON a.dispute_id = f.dispute_id
        ORDER BY f.created_at DESC LIMIT ?""", (limit,))
    stats = db.q1(conn, "SELECT COUNT(*) n, COALESCE(AVG(agreement),0) agr FROM feedback")
    return {"records": rows, "total": stats["n"], "agreement_rate": round(stats["agr"] or 0, 3),
            "note": "Each analyst decision is stored against the AI recommendation and feeds the learning loop."}


@router.get("/api/cases/{case_id}/audit")
def audit_trail(case_id: str, actor: Actor = Depends(resolve_actor)):
    # The internal operational audit trail is analyst-only.
    access.ensure_analyst(actor)
    conn = db.get_db()
    dispute = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (case_id,))
    access.ensure_can_view(dispute, actor)
    return {"events": db.q(conn, "SELECT * FROM audit_events WHERE entity_type='dispute' AND entity_id=? ORDER BY id", (case_id,))}


@router.post("/api/cases/{case_id}/counterfactual")
def counterfactual(case_id: str, actor: Actor = Depends(resolve_actor)):
    # Fairness analysis is an analyst tool; bundle load also enforces ownership.
    access.ensure_analyst(actor)
    conn = db.get_db()
    bundle = store.case_bundle(conn, case_id, actor=actor)
    if not bundle:
        raise HTTPException(404, "case not found")
    d = bundle["dispute"]
    if not d["internal_type"]:
        raise HTTPException(409, "run the pipeline first")
    rows = bundle["evidence"]
    for r in rows:
        r["ai"] = r.get("ai_analysis")
    required = evidence_engine.required_for(d["internal_type"], as_of=d.get("filed_at"))
    collection = evidence_engine.collect(required, rows)
    scored = scoring.score_all(rows)
    integ = {"suspicion_score": d["integrity_score"] or 0.0, "flag": bool(d["integrity_flag"]),
             "reasons": db.jloads(d["integrity_reasons"]) or []}
    cls = {"confidence": d["classification_confidence"] or 0.8}
    ctx = db.jloads(d["ctx_json"]) or {}
    ctx.setdefault("amount_at_risk", d["amount_at_risk"])
    return fairness.counterfactual_check(d["internal_type"].split("-")[0], scored,
                                         collection, integ, cls, ctx)
