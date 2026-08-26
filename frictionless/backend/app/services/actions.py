"""Merchant response + analyst override services.

Merchant response -> new evidence is registered -> evidence re-scored ->
decision recalculated (the backend really re-runs, nothing is faked).

Analyst override -> original vs new decision stored with mandatory reason ->
audit trail + feedback loop updated.
"""
from __future__ import annotations

import uuid

from .. import db
from ..engines import (evidence_engine, scoring, integrity, decision, burden,
                       reasoning, classifier, network_mapping)
from . import audit


def merchant_response(conn, case_id: str, statement: str, evidence_items: list[dict]) -> dict:
    dispute = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (case_id,))
    if not dispute:
        raise ValueError("unknown dispute")
    before = {"decision_action": dispute["decision_action"], "score": dispute["decision_score"]}

    rid = f"MR-{uuid.uuid4().hex[:10]}"
    conn.execute("INSERT INTO merchant_responses (id, dispute_id, statement, evidence_added_json, submitted_at) "
                 "VALUES (?,?,?,?,?)", (rid, case_id, statement, db.jdumps(evidence_items), db.now_iso()))
    added_ids = []
    for item in evidence_items:
        eid = f"EV-{uuid.uuid4().hex[:10]}"
        conn.execute(
            "INSERT INTO evidence (id, dispute_id, item, kind, source, title, asset_path, data_json, verified, acquired_at) "
            "VALUES (?,?,?,?,?,?,?,?,1,?)",
            (eid, case_id, item.get("item", "merchant_response"), item.get("kind", "document"),
             "merchant", item.get("title", "Merchant evidence"), item.get("asset_path"),
             db.jdumps(item.get("data", {})), db.now_iso()))
        added_ids.append(eid)
    # statement itself is evidence
    eid = f"EV-{uuid.uuid4().hex[:10]}"
    conn.execute(
        "INSERT INTO evidence (id, dispute_id, item, kind, source, title, data_json, verified, acquired_at) "
        "VALUES (?,?,?,?,?,?,?,1,?)",
        (eid, case_id, "merchant_response", "structured", "merchant",
         "Merchant response statement", db.jdumps({"statement": statement}), db.now_iso()))
    added_ids.append(eid)
    conn.commit()
    audit.log(conn, "merchant", "merchant_response_submitted", "dispute", case_id,
              after={"statement": statement[:120], "evidence_added": len(evidence_items)},
              reason="Representment window")

    # A response is not automatically a verdict. If the card member is still
    # inside their own evidence window the case keeps waiting, because deciding
    # the moment the merchant files would let the better-organised party close
    # the case before the other had finished answering. The gate owns that call.
    # A response is not automatically a verdict. If the card member is still
    # inside their own evidence window the case keeps waiting, because deciding
    # the moment the merchant files would let the better-organised party close
    # the case before the other had finished answering. The gate owns that call.
    from . import intake
    # A curated case may never have been classified; readiness is meaningless
    # until it is, because nothing knows what the dispute requires.
    fresh = intake.ensure_intake(conn, case_id) or db.q1(
        conn, "SELECT * FROM disputes WHERE id=?", (case_id,))
    state = intake.readiness(conn, fresh)
    already = bool(dispute["decision_action"])
    may = already or state["may_assess"]

    outcome = None
    if may and already:
        # The case has been weighed before, so every image on it has already
        # been through vision. Re-scoring with the merchant's new documents is
        # the whole job.
        outcome = recalculate(conn, case_id, trigger="merchant_response")
    elif may:
        # FIRST assessment. `recalculate` cannot do this one: it reads
        # `ai_analysis_json` off the evidence rows and never runs vision or the
        # document reader, so a case assessed through it would be decided
        # without anyone having looked at the card member's photograph. Run the
        # real thing, unpaced because a merchant is waiting on the response.
        from . import pipeline
        res = pipeline.run_pipeline_sync(conn, case_id, phase="assessment", pace=False)
        dec = res["decision"]
        outcome = {"score": dec["score"], "action": dec["action"],
                   "confidence": dec["confidence"],
                   "explanation": res["explanation"]["text"],
                   "before": {"action": None, "score": None}}

    return {"response_id": rid, "evidence_added": added_ids,
            "assessed_now": bool(outcome),
            "waiting_for": None if may else state["reason"],
            "recalculation": outcome}


def recalculate(conn, case_id: str, trigger: str = "manual") -> dict:
    dispute = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (case_id,))
    if not dispute["internal_type"]:
        # merchant responded before the pipeline ran - classify first
        cls = classifier.run(dispute["description"], dispute["dropdown_selection"],
                             as_of=dispute.get("filed_at"))
        from ..engines import network_mapping
        nm = network_mapping.resolve(cls["type_code"], dispute["network"] or "AMEX")
        conn.execute("UPDATE disputes SET internal_type=?, classification_confidence=?, "
                     "classification_model=?, reason_code=? WHERE id=?",
                     (cls["type_code"], cls["confidence"],
                      f"{cls['model']} ({cls['mode']})", nm["reason_code"], case_id))
        conn.commit()
        dispute = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (case_id,))
        audit.log(conn, "system", "classification_completed", "dispute", case_id,
                  after={"type": cls["type_code"]}, reason="triggered by recalculation")
    ctx = db.jloads(dispute["ctx_json"]) or {}
    integrity_ctx = db.jloads(dispute["integrity_ctx_json"]) or {}
    rows = db.q(conn, "SELECT * FROM evidence WHERE dispute_id=?", (case_id,))
    for r in rows:
        r["data"] = db.jloads(r["data_json"])
        r["ai"] = db.jloads(r["ai_analysis_json"])
    # Read whatever arrived since the first pass. Without this a replacement
    # document, a second photograph and a written response were all stored,
    # re-scored, and never looked at - so each fell back to the flat
    # reliability of its item NAME. Six wrong product listings scored 0.55 and
    # a response of random letters scored 0.74, because no model had seen them.
    from . import enrich
    enrich.analyse_pending(conn, dispute, rows)
    required = evidence_engine.required_for_dispute(dispute)
    collection = evidence_engine.collect(required, rows)
    scored = scoring.score_all(rows)
    for s in scored:
        conn.execute("UPDATE evidence SET relevance=?, reliability=?, strength=?, band=? WHERE id=?",
                     (s["relevance"], s["reliability"], s["strength"], s["band"], s["id"]))
    integ = integrity.run(integrity_ctx)
    cls = {"type_code": dispute["internal_type"], "category": dispute["internal_type"].split("-")[0],
           "confidence": dispute["classification_confidence"] or 0.8}
    dec_ctx = dict(ctx)
    dec_ctx.setdefault("amount_at_risk", dispute["amount_at_risk"])
    # a substantive merchant response improves merchant documentation coverage
    if trigger == "merchant_response":
        dec_ctx["merchant_responded"] = True
    dec = decision.run(cls["category"], scored, collection, integ, cls, dec_ctx)
    burd = burden.for_category(cls["category"])
    expl = reasoning.explain(dec, cls, integ, burd, collection, cls["category"], dec_ctx)

    before = {"action": dispute["decision_action"], "score": dispute["decision_score"]}
    conn.execute(
        "UPDATE disputes SET decision_score=?, decision_action=?, decision_confidence=?, "
        "explanation=?, explanation_facts=?, refund_amount=?, integrity_score=?, integrity_flag=? WHERE id=?",
        (dec["score"], dec["action"], dec["confidence"], expl["text"], db.jdumps(expl["facts"]),
         dec["refund_amount"], integ["suspicion_score"], int(integ["flag"]), case_id))
    conn.execute("INSERT INTO decisions (id, dispute_id, created_at, score, confidence, action, explanation, refund_amount, origin) "
                 "VALUES (?,?,?,?,?,?,?,?,?)",
                 (f"DEC-{uuid.uuid4().hex[:10]}", case_id, db.now_iso(), dec["score"], dec["confidence"],
                  dec["action"], expl["text"], dec["refund_amount"], f"recalculation:{trigger}"))
    conn.commit()
    audit.log(conn, "system", "decision_recalculated", "dispute", case_id,
              before=before, after={"action": dec["action"], "score": dec["score"]},
              reason=f"recalculation after {trigger}")
    return {"score": dec["score"], "action": dec["action"], "confidence": dec["confidence"],
            "explanation": expl["text"], "before": before}


VALID_OVERRIDES = {"accept", "modify", "override", "request_more_evidence", "escalate"}


class ConflictError(ValueError):
    """State conflict (HTTP 409): the requested action doesn't fit the case state."""


def analyst_action(conn, case_id: str, analyst: str, action_taken: str,
                   new_action: str | None, reason: str | None) -> dict:
    if action_taken not in VALID_OVERRIDES:
        raise ValueError(f"invalid action {action_taken}")
    if action_taken in ("modify", "override") and not reason:
        raise ValueError("a reason is required when modifying or overriding the AI decision")
    if action_taken in ("modify", "override") and not new_action:
        raise ValueError("new_action is required when modifying or overriding")

    dispute = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (case_id,))
    if not dispute:
        raise ValueError("unknown dispute")
    original = dispute["decision_action"]
    if original is None and action_taken in ("accept", "modify", "override"):
        raise ConflictError("no AI recommendation exists yet - run the pipeline first")
    final = new_action if action_taken in ("modify", "override") else original
    if action_taken == "request_more_evidence":
        final = "REQUEST_MORE_EVIDENCE"
    if action_taken == "escalate":
        final = "ESCALATE_TO_ANALYST"

    conn.execute("INSERT INTO analyst_actions (id, dispute_id, analyst, action_taken, original_action, new_action, reason, created_at) "
                 "VALUES (?,?,?,?,?,?,?,?)",
                 (f"AA-{uuid.uuid4().hex[:10]}", case_id, analyst, action_taken, original, final,
                  reason, db.now_iso()))
    # Asking for evidence is not a resolution. Marking the case RESOLVED here
    # closed the upload panel on both portals, so the one path where a human
    # had explicitly asked for something was the one path where nobody could
    # send it. The named ask, its window and its notifications are handled by
    # services/evidence_requests.open_request.
    status = "AWAITING_EVIDENCE" if action_taken == "request_more_evidence" else "RESOLVED"
    conn.execute("UPDATE disputes SET decision_action=?, status=? WHERE id=?",
                 (final, status, case_id))
    conn.execute("INSERT INTO feedback (id, dispute_id, ai_action, analyst_action, agreement, created_at) "
                 "VALUES (?,?,?,?,?,?)",
                 (f"FB-{uuid.uuid4().hex[:10]}", case_id, original, final,
                  int(original == final), db.now_iso()))
    conn.commit()
    audit.log(conn, f"analyst:{analyst}", f"analyst_{action_taken}", "dispute", case_id,
              before={"action": original}, after={"action": final}, reason=reason)
    return {"original_action": original, "final_action": final, "analyst": analyst,
            "reason": reason, "logged": True}
