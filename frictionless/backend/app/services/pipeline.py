"""The live 10-stage resolution pipeline.

This is NOT a frontend animation: every stage runs a real engine against the
database, persists its results, writes an audit event, and only then is an
event streamed to the UI (SSE). Stage pacing is configurable for live demo.

Stages:
 01 CLASSIFICATION        06 EVIDENCE SCORING
 02 NETWORK MAPPING       07 DISPUTE INTEGRITY
 03 EVIDENCE MAPPING      08 FAIR-WEIGHTED DECISION
 04 EVIDENCE COLLECTION   09 EXPLANATION
 05 IMAGE ANALYSIS        10 ACTION
"""
from __future__ import annotations

import asyncio
import time
import uuid

from .. import config, db
from ..engines import (classifier, network_mapping, evidence_engine, scoring,
                       integrity, decision, burden, reasoning, vision_engine)
from ..observability import metrics
from . import audit

STAGE_TITLES = [
    "Classification", "Network Mapping", "Evidence Mapping", "Evidence Collection",
    "Image Analysis", "Evidence Scoring", "Dispute Integrity",
    "Fair-Weighted Decision", "Explanation", "Action",
]

STATUS_AFTER_ACTION = {
    "AUTO_APPROVE": "DECIDED",
    "AUTO_DENY": "DECIDED",
    "REPRESENT": "DECIDED",
    "REQUEST_MORE_EVIDENCE": "REQUESTED_EVIDENCE",
    "ESCALATE_TO_ANALYST": "ESCALATED",
}


def _evt(seq: int, stage: str, title: str, detail: str, result: dict, ms: float) -> dict:
    return {"seq": seq, "stage": stage, "title": title, "detail": detail,
            "result": result, "elapsed_ms": ms}


def run_pipeline_sync(conn, case_id: str, emit=None):
    """Execute the full pipeline synchronously (used by tests and the SSE
    wrapper). `emit(stage_event)` is called after each stage."""
    delay = config.STAGE_DELAY
    events: list[dict] = []
    run_started = time.perf_counter()

    def push(stage: str, title: str, detail: str, result: dict, t0: float):
        ms = round((time.perf_counter() - t0) * 1000, 1)
        metrics.record_stage(stage, ms)
        ev = _evt(len(events) + 1, stage, title, detail, result, ms)
        events.append(ev)
        if emit:
            emit(ev)

    bundle_row = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (case_id,))
    if not bundle_row:
        raise ValueError(f"unknown dispute {case_id}")
    ctx = db.jloads(bundle_row["ctx_json"]) or {}
    integrity_ctx = db.jloads(bundle_row["integrity_ctx_json"]) or {}
    txn = db.q1(conn, "SELECT * FROM transactions WHERE id=?", (bundle_row["transaction_id"],))
    product = db.q1(conn, "SELECT * FROM products WHERE id=?", (txn["product_id"],)) if txn else None
    audit.log(conn, "pipeline", "resolution_started", "dispute", case_id,
              after={"status": bundle_row["status"]}, reason="Run AI Resolution triggered")

    # ---------------- 01 CLASSIFICATION -----------------------------------
    t0 = time.perf_counter()
    cls = classifier.run(bundle_row["description"], bundle_row["dropdown_selection"])
    conn.execute("UPDATE disputes SET internal_type=?, classification_confidence=?, "
                 "classification_model=?, status='CLASSIFIED' WHERE id=?",
                 (cls["type_code"], cls["confidence"], f"{cls['model']} ({cls['mode']})", case_id))
    conn.commit()
    audit.log(conn, "pipeline", "classification_completed", "dispute", case_id,
              after={"type": cls["type_code"], "confidence": cls["confidence"]})
    metrics.record_classification(cls, cls.get("confidence_gate", 0.65))
    push("classification", "Classification",
         f"{cls['type_code']} - {cls['label']}",
         cls, t0)
    if delay:
        time.sleep(delay)

    # ---------------- 02 NETWORK MAPPING ----------------------------------
    t0 = time.perf_counter()
    nm = network_mapping.resolve(cls["type_code"], bundle_row["network"] or "AMEX", ctx)
    conn.execute("UPDATE disputes SET reason_code=?, network=? WHERE id=?",
                 (nm["reason_code"], nm["network"], case_id))
    conn.commit()
    audit.log(conn, "pipeline", "network_mapping_completed", "dispute", case_id,
              after={"reason_code": nm["reason_code"]})
    push("network_mapping", "Network Mapping",
         f"{nm['network']} reason code {nm['reason_code']} - {nm['reason_label']}",
         nm, t0)
    if delay:
        time.sleep(delay)

    # ---------------- 03 EVIDENCE MAPPING ----------------------------------
    t0 = time.perf_counter()
    required = evidence_engine.required_for(cls["type_code"])
    audit.log(conn, "pipeline", "evidence_mapping_completed", "dispute", case_id,
              after={"required": len(required)})
    push("evidence_mapping", "Evidence Mapping",
         f"{len(required)} evidence requirements identified for {cls['type_code']}",
         {"required": required}, t0)
    if delay:
        time.sleep(delay)

    # ---------------- 04 EVIDENCE COLLECTION -------------------------------
    t0 = time.perf_counter()
    rows = db.q(conn, "SELECT * FROM evidence WHERE dispute_id=?", (case_id,))
    for r in rows:
        r["data"] = db.jloads(r["data_json"])
        r["ai"] = db.jloads(r["ai_analysis_json"])
    collection = evidence_engine.collect(required, rows)
    conn.execute("UPDATE disputes SET status='EVIDENCE_GATHERED' WHERE id=?", (case_id,))
    conn.commit()
    audit.log(conn, "pipeline", "evidence_collection_completed", "dispute", case_id,
              after={"available": collection["available_count"], "missing": collection["missing_count"],
                     "completeness": collection["completeness_display"]})
    push("evidence_collection", "Evidence Collection",
         f"{collection['available_count']}/{collection['required_count']} collected "
         f"({collection['completeness_display']}% complete)",
         collection, t0)
    if delay:
        time.sleep(delay)

    # ---------------- 05 IMAGE ANALYSIS ------------------------------------
    t0 = time.perf_counter()
    image_results = []
    for r in rows:
        if r["kind"] != "image" or not r["asset_path"]:
            continue
        claim = (r.get("data") or {}).get("claim", ctx.get("claim", "damage"))
        ai = vision_engine.analyse_image(
            r["asset_path"], product["listing_image"] if product else None,
            (product["reference_description"] if product else "") or "",
            product["name"] if product else "product")
        ai["claim"] = claim
        conn.execute("UPDATE evidence SET ai_analysis_json=? WHERE id=?", (db.jdumps(ai), r["id"]))
        r["ai"] = ai
        conn.commit()
        audit.log(conn, "pipeline", "image_analysed", "dispute", case_id,
                  after={"evidence_id": r["id"], "title": r["title"],
                         "match": ai["verification"]["match"],
                         "similarity": ai["verification"]["similarity"],
                         "mode": ai["models"]["mode"]})
        metrics.record_image_analysis(ai)
        image_results.append({"evidence_id": r["id"], "title": r["title"], **ai})
    if image_results:
        st = image_results[0]["models"]["stages"]
        mode_txt = (f"Stage A · {st['A']['name']} — {st['A']['mode'].upper()} · {st['A']['model']} | "
                    f"Stage B · {st['B']['name']} — {st['B']['mode'].upper()} · {st['B']['model']}")
    else:
        mode_txt = "no image evidence"
    push("image_analysis", "Image Analysis",
         f"{len(image_results)} image(s) analysed - {mode_txt}",
         {"images": image_results}, t0)
    if delay:
        time.sleep(delay)

    # ---------------- 06 EVIDENCE SCORING ----------------------------------
    t0 = time.perf_counter()
    scored = scoring.score_all(rows)
    bands = {"STRONG": 0, "MODERATE": 0, "WEAK": 0}
    for s in scored:
        conn.execute("UPDATE evidence SET relevance=?, reliability=?, strength=?, band=? WHERE id=?",
                     (s["relevance"], s["reliability"], s["strength"], s["band"], s["id"]))
        bands[s["band"]] += 1
    conn.commit()
    metrics.record_evidence(collection, scored)
    audit.log(conn, "pipeline", "evidence_scoring_completed", "dispute", case_id, after=bands)
    push("evidence_scoring", "Evidence Scoring",
         f"{bands['STRONG']} strong, {bands['MODERATE']} moderate, {bands['WEAK']} weak, "
         f"{collection['missing_count']} missing",
         {"scored": [{k: s[k] for k in ("id", "item", "title", "source", "strength", "band", "verified")}
                     for s in scored], "bands": bands}, t0)
    if delay:
        time.sleep(delay)

    # ---------------- 07 DISPUTE INTEGRITY ----------------------------------
    t0 = time.perf_counter()
    integ = integrity.run(integrity_ctx)
    conn.execute("UPDATE disputes SET integrity_score=?, integrity_flag=?, integrity_reasons=? WHERE id=?",
                 (integ["suspicion_score"], int(integ["flag"]), db.jdumps(integ["reasons"]), case_id))
    conn.commit()
    audit.log(conn, "pipeline", "integrity_check_completed", "dispute", case_id,
              after={"suspicion": integ["suspicion_score"], "flag": integ["flag"]})
    push("integrity", "Dispute Integrity",
         ("FLAG - human review recommended" if integ["flag"]
          else f"low concern (suspicion {integ['suspicion_score']:.2f})"),
         integ, t0)
    if delay:
        time.sleep(delay)

    # ---------------- 08 FAIR-WEIGHTED DECISION ------------------------------
    t0 = time.perf_counter()
    burd = burden.for_category(cls["category"])
    dec_ctx = dict(ctx)
    dec_ctx.setdefault("amount_at_risk", bundle_row["amount_at_risk"])
    dec = decision.run(cls["category"], scored, collection, integ, cls, dec_ctx)
    metrics.record_decision(dec, cls, integ)
    audit.log(conn, "pipeline", "decision_calculated", "dispute", case_id,
              after={"score": dec["score"], "action": dec["action"], "confidence": dec["confidence"]})
    push("decision", "Fair-Weighted Decision",
         f"score {dec['score']:+.2f} -> {dec['action']}",
         {"decision": dec, "burden_of_proof": burd}, t0)
    if delay:
        time.sleep(delay)

    # ---------------- 09 EXPLANATION -----------------------------------------
    t0 = time.perf_counter()
    expl_t0 = time.perf_counter()
    expl = reasoning.explain(dec, cls, integ, burd, collection, cls["category"], dec_ctx)
    metrics.record_retrieval(bool((expl.get("retrieval") or {}).get("available")),
                             time.perf_counter() - expl_t0,
                             len(expl.get("cited_rules") or []))
    audit.log(conn, "pipeline", "explanation_generated", "dispute", case_id,
              after={"rule": expl["rule_citation"]["id"], "constrained": True})
    push("explanation", "Explanation",
         f"rule-grounded [{expl['rule_citation']['id']}]",
         expl, t0)
    if delay:
        time.sleep(delay)

    # ---------------- 10 ACTION ------------------------------------------------
    t0 = time.perf_counter()
    status = STATUS_AFTER_ACTION[dec["action"]]
    conn.execute(
        "UPDATE disputes SET decision_score=?, decision_action=?, decision_confidence=?, "
        "explanation=?, explanation_facts=?, refund_amount=?, status=?, burden=? WHERE id=?",
        (dec["score"], dec["action"], dec["confidence"], expl["text"], db.jdumps(expl["facts"]),
         dec["refund_amount"], status, db.jdumps(burd), case_id))
    did = f"DEC-{uuid.uuid4().hex[:10]}"
    conn.execute("INSERT INTO decisions (id, dispute_id, created_at, score, confidence, action, explanation, refund_amount, origin) "
                 "VALUES (?,?,?,?,?,?,?,?,?)",
                 (did, case_id, db.now_iso(), dec["score"], dec["confidence"], dec["action"],
                  expl["text"], dec["refund_amount"], "ai_pipeline"))
    if dec["refund_amount"]:
        conn.execute("INSERT INTO refunds (id, dispute_id, amount_inr, status, initiated_at) VALUES (?,?,?,?,?)",
                     (f"RFD-{uuid.uuid4().hex[:10]}", case_id, dec["refund_amount"], "INITIATED", db.now_iso()))
    conn.commit()
    audit.log(conn, "pipeline", "action_issued", "dispute", case_id,
              after={"action": dec["action"], "refund": dec["refund_amount"], "status": status})
    push("action", "Action", dec["action"],
         {"action": dec["action"], "refund_amount": dec["refund_amount"], "status": status,
          "decision_id": did}, t0)

    metrics.record_pipeline_run(config.AI_MODE, dec["action"],
                                time.perf_counter() - run_started)
    audit.log(conn, "pipeline", "resolution_completed", "dispute", case_id,
              after={"action": dec["action"], "confidence": dec["confidence"]})
    return {"events": events, "decision": dec, "explanation": expl,
            "classification": cls, "network_mapping": nm,
            "collection": collection, "integrity": integ, "burden": burd}


async def stream_events(conn, case_id: str, stage_delay: float | None = None):
    """Run the REAL pipeline, then stream its stage events with pacing.

    The events are genuine backend stage results (computation, audit writes
    and persistence happen in run_pipeline_sync) - the stream only paces them
    so the jury can follow along.
    """
    import json

    delay = config.STAGE_DELAY if stage_delay is None else stage_delay
    result = run_pipeline_sync(conn, case_id)
    yield f"event: start\ndata: {json.dumps({'case_id': case_id})}\n\n"
    for ev in result["events"]:
        if delay:
            await asyncio.sleep(delay)
        yield f"event: stage\ndata: {json.dumps(ev, default=str)}\n\n"
    final = {
        "action": result["decision"]["action"],
        "score": result["decision"]["score"],
        "confidence": result["decision"]["confidence"],
        "refund_amount": result["decision"]["refund_amount"],
        "internal_type": result["classification"]["type_code"],
        "reason_code": result["network_mapping"]["reason_code"],
    }
    yield f"event: complete\ndata: {json.dumps(final)}\n\n"
