from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from .. import db
from ..services import access, actions, store
from ..services.access import Actor, resolve_actor

router = APIRouter(tags=["merchant"])


class EvidenceItem(BaseModel):
    item: str
    kind: str = "document"
    title: str
    asset_path: str | None = None
    data: dict = {}


class MerchantResponseIn(BaseModel):
    statement: str
    evidence: list[EvidenceItem] = []


@router.post("/api/cases/{case_id}/merchant-response")
def submit_merchant_response(case_id: str, body: MerchantResponseIn,
                             actor: Actor = Depends(resolve_actor)):
    conn = db.get_db()
    # A merchant may only respond on their own dispute; an analyst (demo) may
    # respond on any. Ownership failure -> uniform 404 (no existence leak).
    dispute = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (case_id,))
    from ..services import access
    access.ensure_can_view(dispute, actor)
    if actor.is_card_member:
        # A representment response is a merchant action, not a card-member one.
        raise HTTPException(403, "merchant access required")
    if not body.statement.strip():
        raise HTTPException(400, "statement required")
    try:
        out = actions.merchant_response(conn, case_id, body.statement,
                                        [e.model_dump() for e in body.evidence])
    except ValueError as exc:
        raise HTTPException(404, str(exc))
    return out


@router.get("/api/cases/{case_id}/evidence-request")
def evidence_request(case_id: str, actor: Actor = Depends(resolve_actor)):
    """What this party still owes, and how far along they are.

    The engine already knows precisely which items are required and which have
    arrived - `evidence_engine.collect` computes it every run - but nothing ever
    showed it to the party being asked. A merchant saw "respond to this dispute"
    with no statement of what would actually satisfy it, which is the difference
    between a demand and a request.

    Scoped: a merchant is shown what THEY owe, a card member what they owe. The
    analyst sees both, because chasing the gap is their job.
    """
    conn = db.get_db()
    dispute = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (case_id,))
    access.ensure_can_view(dispute, actor)

    from ..engines import evidence_engine
    required = evidence_engine.required_for(dispute.get("internal_type") or "")
    rows = db.q(conn, "SELECT * FROM evidence WHERE dispute_id=?", (case_id,))
    for r in rows:
        r["data"] = db.jloads(r["data_json"])
    collection = evidence_engine.collect(required, rows)

    def owed_by(entry: dict) -> str:
        return entry.get("source") or "merchant"

    audience = ("merchant" if actor.is_merchant
                else "card_member" if actor.is_card_member else None)

    def mine(entry: dict) -> bool:
        return audience is None or owed_by(entry) == audience

    outstanding = [{
        "item": m["item"],
        "label": m["item"].replace("_", " "),
        "kind": m.get("kind"),
        "critical": bool(m.get("critical")),
        "owed_by": owed_by(m),
        # why this item is required, not merely that it is
        "answers": m.get("answers") or [],
    } for m in collection["missing"] if mine(m)]

    supplied = [{
        "item": a["item"], "label": a["item"].replace("_", " "),
        "owed_by": owed_by(a), "count": len(a.get("evidence") or []),
        "satisfied_by": a.get("satisfied_by"),
    } for a in collection["available"] if mine(a)]

    total = len(outstanding) + len(supplied)
    return {
        "case_id": case_id,
        "audience": audience or "analyst",
        "required": total,
        "received": len(supplied),
        "outstanding": outstanding,
        "supplied": supplied,
        # A bar that reaches 100% while a CRITICAL item is missing would be a
        # lie, so criticality is reported separately rather than averaged away.
        "progress": round(len(supplied) / total, 2) if total else 1.0,
        "critical_outstanding": [o["item"] for o in outstanding if o["critical"]],
        "complete": not outstanding,
        "deadline": response_deadline_for(dispute, audience),
        "note": ("Missing critical evidence prevents an automatic decision in "
                 "either party's favour - the case routes to a human instead."),
    }


def response_deadline_for(dispute: dict, audience: str | None = None) -> dict:
    """The evidence deadline for ONE party, not "the deadline".

    There are two, they differ by an order of magnitude, and they come from
    different places. Returning the merchant's window to a card member - which
    this did - told a customer they had ten days to send a photograph when the
    service policy gives them twenty-four hours, and cited an Amex regulation
    at them that says nothing about cardholders.
    """
    from ..engines import deadlines
    ctx = db.jloads(dispute.get("ctx_json")) or {}
    ctx.setdefault("network", dispute.get("network") or "AMEX")
    ctx.setdefault("jurisdiction", "IN")
    both = deadlines.for_dispute(dispute, ctx)
    dl = both["card_member"] if audience == "card_member" else both["merchant"]
    window = dl["window"].split()[0]
    out = {
        "audience": audience or "merchant",
        "window": dl["window"],
        "days_total": int(window) if window.isdigit() and "day" in dl["window"] else None,
        "due": dl["due_date"],
        "due_at": dl["due"],
        "days_left": dl["days_left"],
        "hours_left": dl["hours_left"],
        "overdue": dl["expired"],
        "basis": dl["basis"],
        "note": dl.get("note"),
    }
    # Only the merchant's window comes from a published rule. The card member's
    # is ours, and attaching a citation to it would be a fabrication.
    if audience != "card_member":
        out["citation"] = dl.get("citation")
        out["quote"] = dl.get("quote")
    return out