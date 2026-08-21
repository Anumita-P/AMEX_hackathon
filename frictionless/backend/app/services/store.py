"""Read-side case assembly: builds the full case bundle the portals render.

Every read here is scoped by the caller's :class:`~app.services.access.Actor`
(analyst = all, merchant = own merchant, card_member = own disputes) and PII is
projected per role via :mod:`app.services.pii`. Filtering happens in SQL, never
by hiding rows after fetching the global set.
"""
from __future__ import annotations

from .. import db
from . import access, pii
from .access import Actor


def case_bundle(conn, case_id: str, actor: Actor | None = None) -> dict | None:
    actor = actor or Actor()  # default: analyst (full access)
    dispute = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (case_id,))
    if not dispute:
        return None
    # Ownership check: raises 404 for a dispute outside the actor's scope so a
    # swapped/guessed id never reveals another party's case.
    access.ensure_can_view(dispute, actor)

    cm = db.q1(conn, "SELECT * FROM card_members WHERE id=?", (dispute["card_member_id"],))
    merchant = db.q1(conn, "SELECT * FROM merchants WHERE id=?", (dispute["merchant_id"],))
    txn = db.q1(conn, "SELECT * FROM transactions WHERE id=?", (dispute["transaction_id"],))
    product = db.q1(conn, "SELECT * FROM products WHERE id=?", (txn["product_id"],)) if txn else None
    shipment = db.q1(conn, "SELECT * FROM shipments WHERE transaction_id=?", (dispute["transaction_id"],))
    policy = db.q1(conn, "SELECT * FROM policies WHERE merchant_id=?", (dispute["merchant_id"],))
    evidence = db.q(conn, "SELECT * FROM evidence WHERE dispute_id=? ORDER BY acquired_at", (case_id,))
    # Optional access history (accountability): who viewed/downloaded each item.
    history: dict[str, list] = {}
    if evidence:
        ph = ",".join("?" * len(evidence))
        for h in db.q(conn,
                      f"SELECT entity_id, actor, action, ts FROM audit_events "
                      f"WHERE entity_type='evidence' AND entity_id IN ({ph}) ORDER BY id",
                      tuple(ev["id"] for ev in evidence)):
            history.setdefault(h["entity_id"], []).append(h)
    for ev in evidence:
        ev["data"] = db.jloads(ev["data_json"])
        ev["ai_analysis"] = db.jloads(ev["ai_analysis_json"])
        ev["access_history"] = history.get(ev["id"], [])
    responses = db.q(conn, "SELECT * FROM merchant_responses WHERE dispute_id=? ORDER BY submitted_at", (case_id,))
    for r in responses:
        r["evidence_added"] = db.jloads(r["evidence_added_json"])
    decisions = db.q(conn, "SELECT * FROM decisions WHERE dispute_id=? ORDER BY created_at", (case_id,))
    overrides = db.q(conn, "SELECT * FROM analyst_actions WHERE dispute_id=? ORDER BY created_at", (case_id,))
    audit = db.q(conn, "SELECT * FROM audit_events WHERE entity_type='dispute' AND entity_id=? ORDER BY id", (case_id,))
    bundle = {
        "dispute": dispute, "card_member": pii.project_card_member(cm, actor),
        "merchant": merchant, "transaction": txn,
        "product": product, "shipment": shipment, "policy": policy, "evidence": evidence,
        "merchant_responses": responses, "decisions": decisions, "analyst_overrides": overrides,
        "audit_trail": audit,
    }
    if not actor.is_analyst:
        # Internal operational detail (analyst decisions + workflow audit trail)
        # is never served outside the analyst role - enforced server-side, not
        # merely hidden in the UI.
        bundle.pop("analyst_overrides", None)
        bundle.pop("audit_trail", None)
    return bundle


def list_cases(conn, portal: str | None = None, curated_only: bool = False,
               actor: Actor | None = None) -> list[dict]:
    actor = actor or Actor()  # default: analyst (full access)
    sql = """SELECT d.*, cm.name AS customer_name, m.name AS merchant_name,
                    t.amount_inr, t.txn_ts
             FROM disputes d
             JOIN card_members cm ON cm.id=d.card_member_id
             JOIN merchants m ON m.id=d.merchant_id
             JOIN transactions t ON t.id=d.transaction_id"""
    where, params = [], []
    if curated_only:
        where.append("d.curated=1")
    if portal == "merchant":
        where.append("d.status IN ('FILED','CLASSIFIED','EVIDENCE_GATHERED','MERCHANT_WINDOW','REQUESTED_EVIDENCE','DECIDED','ESCALATED')")
    # Role scope is applied in SQL (server-side), never by hiding rows client-side.
    clauses, scope_params = access.scope_clauses(actor)
    where.extend(clauses)
    params.extend(scope_params)
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY d.curated DESC, d.filed_at DESC LIMIT 400"
    rows = db.q(conn, sql, tuple(params))
    return [pii.project_list_row(r, actor) for r in rows]
