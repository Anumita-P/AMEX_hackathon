"""Role-scoped reporting (MVP).

Reports are generated from the SAME server-side filtered dataset as the portals
- never by exporting the global set and filtering in the browser. The scope is
applied in SQL via :func:`app.services.access.scope_clauses`.

Exports:
    GET /api/reports/summary       -> JSON metrics for the actor's scope
    GET /api/reports/disputes.csv  -> CSV download for the actor's scope

PII policy: customer names are masked in exports for every role (data
minimization). Merchant names (business, not personal PII) are kept.
"""
from __future__ import annotations

import csv
import io

from fastapi import APIRouter, Depends
from fastapi.responses import Response

from .. import db
from ..services import access, pii
from ..services.access import Actor, resolve_actor

router = APIRouter(tags=["reports"])

# Columns exported to CSV. No phone/email/address; customer name masked.
CSV_COLUMNS = [
    "case_no", "filed_at", "internal_type", "reason_code", "network", "status",
    "decision_action", "amount_at_risk", "refund_amount", "decision_confidence",
    "merchant_name", "customer_ref",
]


def _scoped_where(actor: Actor) -> tuple[str, list]:
    clauses, params = access.scope_clauses(actor)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    return where, params


@router.get("/api/reports/summary")
def report_summary(actor: Actor = Depends(resolve_actor)):
    conn = db.get_db()
    where, params = _scoped_where(actor)

    def one(sql: str, p: list = ()):
        return db.q1(conn, sql, tuple(p))

    total = one(f"SELECT COUNT(*) n FROM disputes d{where}", params)["n"]
    amount = one(f"SELECT COALESCE(SUM(amount_at_risk),0) s FROM disputes d{where}", params)["s"]
    pending = one(f"SELECT COUNT(*) n FROM disputes d{where}"
                  + (" AND" if where else " WHERE") + " decision_action IS NULL", params)["n"]
    resolved = one(f"SELECT COUNT(*) n FROM disputes d{where}"
                   + (" AND" if where else " WHERE") + " decision_action IS NOT NULL", params)["n"]
    auto_approved = one(f"SELECT COUNT(*) n FROM disputes d{where}"
                        + (" AND" if where else " WHERE") + " decision_action='AUTO_APPROVE'", params)["n"]
    escalated = one(f"SELECT COUNT(*) n FROM disputes d{where}"
                    + (" AND" if where else " WHERE") + " decision_action='ESCALATE_TO_ANALYST'", params)["n"]
    refunds = one(f"SELECT COALESCE(SUM(refund_amount),0) s FROM disputes d{where}", params)["s"]

    outcomes = db.q(conn,
                    f"SELECT COALESCE(decision_action,'PENDING') action, COUNT(*) n "
                    f"FROM disputes d{where} GROUP BY 1 ORDER BY n DESC", tuple(params))
    by_type = db.q(conn,
                   f"SELECT COALESCE(internal_type,'UNCLASSIFIED') type, COUNT(*) n "
                   f"FROM disputes d{where} GROUP BY 1 ORDER BY n DESC", tuple(params))
    by_reason = db.q(conn,
                     f"SELECT COALESCE(reason_code,'UNMAPPED') reason_code, COUNT(*) n "
                     f"FROM disputes d{where} GROUP BY 1 ORDER BY n DESC", tuple(params))

    return {
        "role": actor.role,
        "merchant_id": actor.merchant_id,
        "card_member_id": actor.card_member_id,
        "synthetic_data": True,
        "total_disputes": total,
        "total_amount_inr": round(amount),
        "total_refunds_inr": round(refunds),
        "pending": pending,
        "resolved": resolved,
        "auto_approved": auto_approved,
        "escalated_human_review": escalated,
        "outcomes": outcomes,
        "by_dispute_type": by_type,
        "by_reason_code": by_reason,
    }


@router.get("/api/reports/disputes.csv")
def report_csv(actor: Actor = Depends(resolve_actor)):
    conn = db.get_db()
    where, params = _scoped_where(actor)
    rows = db.q(conn,
                "SELECT d.case_no, d.filed_at, d.internal_type, d.reason_code, d.network, "
                "d.status, d.decision_action, d.amount_at_risk, d.refund_amount, "
                "d.decision_confidence, m.name AS merchant_name, cm.name AS customer_name "
                f"FROM disputes d JOIN merchants m ON m.id=d.merchant_id "
                f"JOIN card_members cm ON cm.id=d.card_member_id{where} "
                "ORDER BY d.filed_at DESC", tuple(params))

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(CSV_COLUMNS)
    for r in rows:
        writer.writerow([
            r["case_no"], r["filed_at"], r["internal_type"], r["reason_code"], r["network"],
            r["status"], r["decision_action"], r["amount_at_risk"], r["refund_amount"],
            r["decision_confidence"], r["merchant_name"],
            pii.mask_name(r["customer_name"]),   # PII minimization in exports
        ])

    scope = actor.role if actor.is_analyst else (actor.merchant_id or actor.card_member_id)
    filename = f"frictionless-report-{actor.role}-{scope}.csv"
    return Response(
        content=buf.getvalue(), media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'})
