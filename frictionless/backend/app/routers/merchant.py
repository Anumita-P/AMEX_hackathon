from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from .. import db
from ..services import actions, store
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
