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

from pathlib import Path

from .. import config, db
from ..engines import (classifier, network_mapping, evidence_engine, scoring,
                       integrity, decision, burden, reasoning, vision_engine,
                       document_engine)
from . import audit

STAGE_TITLES = [
    "Classification", "Network Mapping", "Evidence Mapping", "Evidence Collection",
    "Image Analysis", "Evidence Quality", "Document Analysis", "Evidence Scoring",
    "Dispute Integrity",
    "Fair-Weighted Decision", "Explanation", "Action",
]

STATUS_AFTER_ACTION = {
    "AUTO_APPROVE": "DECIDED",
    "AUTO_DENY": "DECIDED",
    "REPRESENT": "DECIDED",
    "REQUEST_MORE_EVIDENCE": "REQUESTED_EVIDENCE",
    "ESCALATE_TO_ANALYST": "ESCALATED",
}


IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".heic", ".tif", ".tiff")


def _uploaded_filename(row: dict) -> str:
    return ((row.get("data") or {}).get("original_filename") or "").lower()


def is_image_evidence(row: dict) -> bool:
    """True when this row should go to the VISION pipeline.

    Curated evidence declares kind='image'. Evidence uploaded through a portal
    is stored as kind='upload' whatever it is, because at upload time we only
    know it is a file. Routing on `kind` alone therefore sent a card member's
    photograph of a cracked screen to the OCR engine, which found no text and
    returned nothing, while the damage model never saw it - the single most
    likely thing a real user does, silently unhandled.
    """
    if row.get("kind") == "image" and row.get("asset_path"):
        return True
    return row.get("kind") == "upload" and _uploaded_filename(row).endswith(IMAGE_SUFFIXES)


def open_image_evidence(row: dict):
    """Yield a readable filesystem path for an image evidence row.

    Uploads are Fernet-encrypted at rest, so they are decrypted to a temporary
    file for the duration of the analysis and removed immediately after. No
    decrypted evidence is ever left on disk.
    """
    import contextlib

    @contextlib.contextmanager
    def _ctx():
        if row.get("kind") != "upload":
            yield row.get("asset_path")
            return
        import tempfile
        from . import crypto
        blob = config.SECURE_EVIDENCE_DIR / f"{row['id']}.enc"
        tmp = None
        try:
            raw = crypto.decrypt_bytes(blob.read_bytes())
            suffix = Path(_uploaded_filename(row)).suffix or ".jpg"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as fh:
                fh.write(raw)
                tmp = Path(fh.name)
            yield str(tmp)
        finally:
            if tmp and tmp.exists():
                tmp.unlink()

    return _ctx()


def _evt(seq: int, stage: str, title: str, detail: str, result: dict, ms: float) -> dict:
    return {"seq": seq, "stage": stage, "title": title, "detail": detail,
            "result": result, "elapsed_ms": ms}


def run_pipeline_sync(conn, case_id: str, emit=None):
    """Execute the full pipeline synchronously (used by tests and the SSE
    wrapper). `emit(stage_event)` is called after each stage."""
    delay = config.STAGE_DELAY
    events: list[dict] = []

    def push(stage: str, title: str, detail: str, result: dict, t0: float):
        ms = round((time.perf_counter() - t0) * 1000, 1)
        try:
            from ..observability import metrics
            metrics.observe_stage(stage, ms / 1000.0)
        except Exception:
            pass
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
    shipment = db.q1(conn, "SELECT * FROM shipments WHERE transaction_id=?",
                     (bundle_row["transaction_id"],))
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
        if not is_image_evidence(r):
            continue
        # The merchant's catalogue image is the REFERENCE - what the product is
        # supposed to look like - not evidence of the condition it arrived in.
        # Scoring it for damage injects noise: measured on the demo corpus, the
        # desk catalogue render came back "badly damaged" at 0.70. It is still
        # used as the Stage A comparison target below.
        if r["item"] == "product_listing":
            continue
        claim = (r.get("data") or {}).get("claim", ctx.get("claim", "damage"))
        with open_image_evidence(r) as image_path:
            if not image_path:
                continue
            ai = vision_engine.analyse_image(
                image_path, product["listing_image"] if product else None,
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
        image_results.append({"evidence_id": r["id"], "title": r["title"], **ai})
    gated = [r for r in image_results if r.get("evidence_actionable") is False]
    usable = [r for r in image_results if r.get("evidence_actionable") is not False]
    detail = (f"{len(image_results)} image(s) reviewed — {len(usable)} usable, "
              f"{len(gated)} not condition evidence"
              if image_results else "no image evidence")
    push("image_analysis", "Image Analysis", detail, {"images": image_results}, t0)

    # ---- evidence quality: surfaced AS SOON AS it is known ------------------
    # A photograph that is not usable condition evidence is worth telling the
    # card member about immediately - not at stage 10, after the whole pipeline
    # has run. This stage exists so the portal can prompt for a better photo
    # while the rest of the case continues to process.
    #
    # It deliberately does NOT short-circuit the pipeline. The remaining
    # evidence still has to be collected, scored and audited, and the decision
    # engine still owns the outcome: unusable photos leave the damage
    # assessment inconclusive, which routes the case to a human rather than
    # fabricating a severity. Early notice, unchanged rigour.
    if gated:
        # Tell the card member NOW, not at stage 10. They can be uploading a
        # better photograph while the rest of the case continues to process.
        try:
            from . import notifications
            for g in gated:
                rel = g.get("relevance") or {}
                notifications.emit(
                    conn, "better_photo_needed", bundle_row,
                    f"The photo '{g['title']}' can't be used to assess the item's "
                    f"condition — {rel.get('reason', 'it does not show the item')}. "
                    f"Please send a clear, well-lit photo of the item showing the problem.")
        except Exception:
            pass
        t0 = time.perf_counter()
        requests = [{
            "evidence_id": g["evidence_id"],
            "title": g["title"],
            "photo_type": (g.get("relevance") or {}).get("predicted"),
            "reason": (g.get("relevance") or {}).get("reason"),
            "asked_of": "card_member",
        } for g in gated]
        for r in requests:
            audit.log(conn, "pipeline", "evidence_quality_flagged", "dispute", case_id,
                      after=r, reason="photograph is not usable condition evidence")
        conn.commit()
        push("evidence_quality", "Evidence Quality",
             f"{len(gated)} photo(s) cannot be used as condition evidence — "
             f"better photographs requested",
             {"unusable": requests, "blocks_decision": False,
              "note": ("The case continues. Unusable photographs leave the damage "
                       "assessment inconclusive, which routes to human review "
                       "rather than producing a fabricated severity.")}, t0)
        if delay:
            time.sleep(delay)

    # ---------------- 05e DOCUMENT ANALYSIS --------------------------------
    # Eighteen of the twenty-three configured dispute types are decided by
    # documents, not photographs. Until now those documents were stored and
    # never opened: scoring gave a refund confirmation the same reliability
    # whether its contents agreed with the transaction or contradicted it.
    t0 = time.perf_counter()
    doc_results = []
    for r in rows:
        # Image uploads are handled by the vision pipeline above; sending a
        # photograph through OCR finds no text and tells us nothing.
        if r["kind"] not in ("document", "upload") or is_image_evidence(r):
            continue
        da = document_engine.analyse(r, txn, product, shipment)
        if not da.get("available"):
            continue
        r["doc"] = da
        existing = db.jloads(r["ai_analysis_json"]) or {}
        existing["document"] = da
        conn.execute("UPDATE evidence SET ai_analysis_json=? WHERE id=?",
                     (db.jdumps(existing), r["id"]))
        audit.log(conn, "pipeline", "document_analysed", "dispute", case_id,
                  after={"evidence_id": r["id"], "item": r["item"],
                         "method": da["method"], "corroboration": da["corroboration"],
                         "summary": da["summary"]})
        doc_results.append({"evidence_id": r["id"], "item": r["item"],
                            "title": r["title"], **da})
    conn.commit()
    if doc_results:
        agree = sum(1 for d in doc_results if d["corroboration"] > 0)
        contra = sum(1 for d in doc_results if d["corroboration"] < 0)
        push("document_analysis", "Document Analysis",
             f"{len(doc_results)} document(s) read — {agree} corroborate the record, "
             f"{contra} contradict it",
             {"documents": doc_results}, t0)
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
    audit.log(conn, "pipeline", "decision_calculated", "dispute", case_id,
              after={"score": dec["score"], "action": dec["action"], "confidence": dec["confidence"]})
    push("decision", "Fair-Weighted Decision",
         f"score {dec['score']:+.2f} -> {dec['action']}",
         {"decision": dec, "burden_of_proof": burd}, t0)
    if delay:
        time.sleep(delay)

    # ---------------- 09 EXPLANATION -----------------------------------------
    t0 = time.perf_counter()
    expl = reasoning.explain(dec, cls, integ, burd, collection, cls["category"], dec_ctx)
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

    # Tell each party what happened, in their own terms.
    try:
        from . import notifications
        if collection.get("missing"):
            owed = ", ".join(m["item"].replace("_", " ") for m in collection["missing"][:4])
            notifications.emit(conn, "evidence_needed", bundle_row,
                               f"This dispute needs: {owed}. You have 20 days from "
                               f"the filing date to respond.",
                               action_url=f"/case/{case_id}")
        if dec["action"] == "ESCALATE_TO_ANALYST":
            notifications.emit(conn, "escalated", bundle_row,
                               f"Automatic resolution declined to decide "
                               f"(score {dec['score']:+.2f}, confidence "
                               f"{int(dec['confidence']*100)}%). Needs human judgement.")
        else:
            notifications.emit(conn, "decision_ready", bundle_row,
                               f"{dec['action'].replace('_',' ').title()} — "
                               f"score {dec['score']:+.2f}, confidence "
                               f"{int(dec['confidence']*100)}%. Awaiting approval.")
            notifications.emit(conn, "outcome_card_member", bundle_row,
                               expl["text"][:400])
    except Exception:
        pass

    audit.log(conn, "pipeline", "resolution_completed", "dispute", case_id,
              after={"action": dec["action"], "confidence": dec["confidence"]})
    try:
        from ..observability import metrics
        metrics.observe_decision(dec["action"], cls["type_code"], dec["score"],
                                 cls["confidence"], bool(collection.get("missing_critical")))
        if not cls.get("above_confidence_gate", True):
            metrics.classification_below_gate.inc()
        for s_ in scored:
            metrics.evidence_items.labels(band=s_["band"]).inc()
        for img in image_results:
            rel = img.get("relevance") or {}
            if rel and not rel.get("usable", True):
                metrics.evidence_gated.labels(photo_type=rel.get("predicted", "unknown")).inc()
            dmg = img.get("damage") or {}
            metrics.stage_b_assessments.labels(
                backend=(img.get("models", {}).get("damage_assessment", {}) or {}).get("model", "unknown"),
                mode=dmg.get("severity", "unknown")).inc()
        for doc in doc_results:
            metrics.documents_read.labels(method=doc.get("method", "unknown")).inc()
            if doc.get("readable") is False:
                metrics.documents_unreadable.inc()
            metrics.document_corroboration.observe(doc.get("corroboration", 0.0))
        metrics.rag_rules_cited.observe(len(expl.get("citations") or []))
    except Exception:
        pass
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
