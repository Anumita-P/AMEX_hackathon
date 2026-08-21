import uuid

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from .. import db
from ..services import store
from ..services.access import Actor, resolve_actor

router = APIRouter(tags=["cases"])


def _conn():
    return db.get_db()


class DisputeIntake(BaseModel):
    description: str
    dropdown_selection: str = ""
    amount_inr: float
    customer_name: str = "New Card Member (Synthetic)"
    merchant_name: str = "New Merchant (Synthetic)"
    product_name: str = "Unspecified product"


CLAIM_BY_CATEGORY = {"QD": "damage", "NR": "non_receipt", "BA": "duplicate",
                     "FR": "fraud", "AR": "fraud", "SP": "service"}


@router.post("/api/disputes")
def create_dispute(body: DisputeIntake, actor: Actor = Depends(resolve_actor)):
    """Dispute intake: creates the case record + linked synthetic transaction.
    Analyst-operated intake (demo filing desk); the AI pipeline runs when the
    analyst triggers resolution."""
    from ..services import access
    access.ensure_analyst(actor)
    conn = _conn()
    if body.amount_inr <= 0:
        raise HTTPException(400, "amount must be positive")
    from ..engines import classifier
    quick = classifier.run(body.description, body.dropdown_selection or None)
    cat = quick["category"]
    cm_id, m_id, p_id, t_id = (f"CM-N{uuid.uuid4().hex[:6]}", f"M-N{uuid.uuid4().hex[:6]}",
                               f"P-N{uuid.uuid4().hex[:6]}", f"T-N{uuid.uuid4().hex[:6]}")
    did = f"D-N{uuid.uuid4().hex[:8]}"
    now = db.now_iso()
    conn.execute("INSERT INTO card_members VALUES (?,?,?,?,?)",
                 (cm_id, body.customer_name, "2024-01-01", "Delhi", "ne•••@example.com"))
    conn.execute("INSERT INTO merchants VALUES (?,?,?,?,?)",
                 (m_id, body.merchant_name, "General", 3.0, 0.7))
    conn.execute("INSERT INTO products VALUES (?,?,?,?,?,?,?)",
                 (p_id, m_id, body.product_name, f"SKU-{p_id}", body.amount_inr, None, "synthetic intake"))
    conn.execute("INSERT INTO transactions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                 (t_id, cm_id, m_id, p_id, body.amount_inr, "INR", now,
                  f"AUTH-{uuid.uuid4().hex[:6]}", "online", "known-device", "Delhi", 1))
    conn.execute(
        "INSERT INTO disputes (id, case_no, card_member_id, merchant_id, transaction_id, description, "
        "dropdown_selection, status, filed_at, network, amount_at_risk, curated, demo_key, ctx_json, "
        "integrity_ctx_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,0,'intake',?,?)",
        (did, f"D-2026-N{uuid.uuid4().hex[:5]}", cm_id, m_id, t_id, body.description,
         body.dropdown_selection, "FILED", now, "AMEX", body.amount_inr,
         db.jdumps({"claim": CLAIM_BY_CATEGORY.get(cat, "damage"),
                    "merchant_doc_items": ["merchant_packaging_qc"] if cat == "QD" else [],
                    "amount_at_risk": body.amount_inr}),
         db.jdumps({"prior_disputes_90d": 0, "merchant_dispute_rate_pct": 3.0, "txn_hour": 12,
                    "device_known": True, "location_matches": True, "prior_cm_merchant_disputes": 0})))
    conn.commit()
    from ..services import audit
    audit.log(conn, "card_member", "dispute_filed", "dispute", did,
              after={"amount": body.amount_inr}, reason="Intake")
    return {"id": did, "status": "FILED", "quick_classification_hint": quick["type_code"],
            "hint_confidence": quick["confidence"]}


@router.get("/api/cases")
def list_cases(portal: str | None = None, curated: bool = False,
               actor: Actor = Depends(resolve_actor)):
    """Role-scoped list. Analyst = all; merchant/card_member = only their own.
    Filtering is applied server-side in SQL."""
    rows = store.list_cases(_conn(), portal=portal, curated_only=curated, actor=actor)
    return {"count": len(rows), "cases": rows, "role": actor.role, "synthetic_data": True}


@router.get("/api/cases/{case_id}")
def case_detail(case_id: str, actor: Actor = Depends(resolve_actor)):
    """Full bundle, but only if the actor owns the dispute (else uniform 404)."""
    bundle = store.case_bundle(_conn(), case_id, actor=actor)
    if not bundle:
        raise HTTPException(404, "case not found")
    return bundle


@router.get("/api/cases/by-demo/{demo_key}")
def case_by_demo_key(demo_key: str, actor: Actor = Depends(resolve_actor)):
    row = db.q1(_conn(), "SELECT id FROM disputes WHERE demo_key=?", (demo_key,))
    if not row:
        raise HTTPException(404, "demo case not found")
    bundle = store.case_bundle(_conn(), row["id"], actor=actor)
    if not bundle:
        raise HTTPException(404, "demo case not found")
    return bundle


@router.get("/api/demo/cases")
def demo_cases(actor: Actor = Depends(resolve_actor)):
    """Curated demo scenarios — analyst-only (lists cases across all parties).
    Data-driven (works for any number of curated cases - nothing here is
    hard-coded to a fixed count)."""
    from ..services import access
    access.ensure_analyst(actor)
    rows = db.q(_conn(),
                "SELECT d.id, d.demo_key, d.case_no, d.description, d.internal_type, d.status, "
                "d.decision_action, cm.name AS customer_name, m.name AS merchant_name, t.amount_inr "
                "FROM disputes d JOIN card_members cm ON cm.id=d.card_member_id "
                "JOIN merchants m ON m.id=d.merchant_id JOIN transactions t ON t.id=d.transaction_id "
                "WHERE d.curated=1 ORDER BY d.case_no")
    return {"count": len(rows), "cases": rows, "role": actor.role}
