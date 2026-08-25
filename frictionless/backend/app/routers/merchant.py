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
    required = evidence_engine.required_for_dispute(dispute)
    rows = db.q(conn, "SELECT * FROM evidence WHERE dispute_id=?", (case_id,))
    for r in rows:
        r["data"] = db.jloads(r["data_json"])
        # The stored analysis carries the misfiling verdict. Without parsing it
        # here the endpoint could not see that a document had been rejected, so
        # the one item worth asking for was the one item it never listed.
        r["ai"] = db.jloads(r["ai_analysis_json"])
    collection = evidence_engine.collect(required, rows)

    def owed_by(entry: dict) -> str:
        return entry.get("source") or "merchant"

    audience = ("merchant" if actor.is_merchant
                else "card_member" if actor.is_card_member else None)

    def mine(entry: dict) -> bool:
        if audience is None:
            return True
        src = owed_by(entry)
        # Network-sourced records - authorisation logs, settlement status,
        # processor extracts - are held by the merchant's acquirer, and in
        # practice the merchant is the party who produces them. Filtering them
        # out left billing disputes with items nobody could ever upload.
        if audience == "merchant" and src == "network":
            return True
        return src == audience

    outstanding = [{
        "item": m["item"],
        "label": m["item"].replace("_", " "),
        "kind": m.get("kind"),
        "critical": bool(m.get("critical")),
        "owed_by": owed_by(m),
        # why this item is required, not merely that it is
        "answers": m.get("answers") or [],
        # A rejected file leaves its requirement outstanding, and it arrives
        # here carrying the reader's sentence. Without this the item would be
        # listed as simply missing, to a party who has already sent it once and
        # has no way to learn what was wrong with what they sent.
        "rejected": m.get("rejected"),
    } for m in collection["missing"] if mine(m)]

    def _rejected(entry: dict) -> dict | None:
        """Was what arrived actually the document it was filed as?"""
        for ev in entry.get("evidence") or []:
            ai = db.jloads(ev.get("ai_analysis_json")) or {}
            d = ai.get("document") or {}
            bad = d.get("misfiled") or d.get("contradicted")
            if bad:
                return bad
        return None

    supplied = [{
        "item": a["item"], "label": a["item"].replace("_", " "),
        "owed_by": owed_by(a), "count": len(a.get("evidence") or []),
        "satisfied_by": a.get("satisfied_by"),
        # Everything supplied can be replaced - people attach the wrong file, and
        # until now the only way to correct it was to have never made the mistake.
        "replaceable": True,
        # And when the file was not the document it claimed to be, say so here
        # rather than only in a notification the merchant may never open.
        "rejected": _rejected(a),
    } for a in collection["available"] if mine(a)]

    # When the engine has asked for more evidence, say what it is asking for.
    # Requirements can be complete and the decision still turn on something that
    # is on file but unverified - "card member wins once they prove it" - and
    # that is exactly the case where both portals used to show "evidence
    # requested" over an empty list.
    if (dispute.get("decision_action") == "REQUEST_MORE_EVIDENCE"
            and not outstanding):
        from ..engines import decision as _decision
        already = {o["item"] for o in outstanding}
        for ask in _decision.requestable(collection, rows):
            if ask["item"] in already or not mine({"source": ask["source"]}):
                continue
            entry = next((a for a in collection["available"]
                          if a["item"] == ask["item"]), {})
            outstanding.append({
                "item": ask["item"],
                "label": ask["item"].replace("_", " "),
                "kind": entry.get("kind"),
                "critical": ask["critical"],
                "owed_by": ask["source"],
                "answers": entry.get("answers") or [],
                # Say WHY it is being asked for again, so re-uploading the same
                # file does not look like the only option.
                "strengthens": ask["why"],
            })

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
        # A window of minutes has to be reported in seconds or the portal can
        # only render "0 of days left", which reads as expired when there is
        # most of the window still to run.
        "seconds_left": dl["seconds_left"],
        "started": dl["started"],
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