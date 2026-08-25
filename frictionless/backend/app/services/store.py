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
    # Same retrieved window the list rows carry, so the case page and the table
    # can never disagree about when a merchant must respond by.
    _attach_response_window([dispute])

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
    _attach_response_window(rows)
    _attach_review_state(conn, rows)
    return [pii.project_list_row(r, actor) for r in rows]


def _attach_review_state(conn, rows: list[dict]) -> None:
    """Has a human looked at this decision, and did they agree?

    An automated outcome nobody has checked and one an analyst has confirmed are
    very different objects to an operations team, and the queue could not tell
    them apart - so "auto-resolved: 20%" mixed decisions that had been reviewed
    with decisions that had merely happened. Three states:

        verified    an analyst accepted the engine's decision
        superseded  an analyst overrode or modified it
        unreviewed  no human has looked at it yet

    Read from `analyst_actions`, which already records every one of them with a
    mandatory reason; nothing new is stored.
    """
    if not rows:
        return
    seen: dict[str, str] = {}
    try:
        for a in db.q(conn, "SELECT dispute_id, action_taken FROM analyst_actions "
                            "ORDER BY created_at ASC"):
            taken = (a.get("action_taken") or "").lower()
            if taken in ("override", "modify"):
                seen[a["dispute_id"]] = "superseded"
            elif taken == "accept" and seen.get(a["dispute_id"]) != "superseded":
                seen[a["dispute_id"]] = "verified"
    except Exception:
        return
    for r in rows:
        r["review_state"] = (seen.get(r["id"])
                             or ("unreviewed" if r.get("decision_action") else "pending"))


def _attach_response_window(rows: list[dict]) -> None:
    """Put the merchant's real response deadline on every row.

    The frontend used to compute this itself as filed_at + 14 days. That number
    appeared nowhere in the regulations - the app was simultaneously showing 20
    days in one notification, 14 in the case tables and, once the rulebook was
    actually consulted, 10 for India. A legal deadline is not something a UI
    should be inventing, so it is computed here, once, from the retrieved rule.
    """
    if not rows:
        return
    from datetime import datetime, timedelta, timezone

    from ..engines import deadlines

    # One retrieval for the batch: the window depends on jurisdiction and
    # network, which are the same across a portal's cases.
    first = rows[0]
    ctx = db.jloads(first.get("ctx_json")) or {}
    ctx.setdefault("network", first.get("network") or "AMEX")
    ctx.setdefault("jurisdiction", "IN")
    win = deadlines.merchant_window(ctx)
    days = win["days"]
    # This used to compute filed_at + window_days itself, which ignored three
    # things the clock service knows: that the merchant's window starts when
    # there is something to answer rather than at filing, that a demo run uses
    # short windows, and that a re-request opens a NEW window. A merchant asked
    # for a document three minutes ago was shown "10 days remaining", because
    # the number came from the filing date and nothing else.
    for r in rows:
        row_ctx = db.jloads(r.get("ctx_json")) or {}
        row_ctx.setdefault("network", r.get("network") or "AMEX")
        row_ctx.setdefault("jurisdiction", "IN")
        block = deadlines.for_dispute(r, row_ctx, window=win)["merchant"]
        r["response_window_days"] = days
        r["response_window"] = block["window"]
        r["response_due"] = block["due_date"]
        r["response_days_left"] = block["days_left"]
        r["response_seconds_left"] = block["seconds_left"]
        r["response_started"] = block["started"]
        r["response_overdue"] = block["expired"]
        r["response_basis"] = win["basis"]
