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
    if row.get("kind") != "upload" or not _uploaded_filename(row).endswith(IMAGE_SUFFIXES):
        return False
    # A PNG is not necessarily a photograph of the goods. The merchant uploads a
    # QC certificate and a delivery slip as images too, and routing on the file
    # extension sent a picture of a printed document to the damage model, which
    # dutifully reported the certificate "damaged, moderate". Worse, that reading
    # carries a `product_consistent` flag, and a False there is read by
    # _qd_merchant_docs as "the merchant's own records contradict the merchant
    # position" - a +0.85 swing against them, from a document they were asked for.
    #
    # The requirement itself already says what each item is, so use that: only an
    # item declared `kind: image` in evidence_rules.yaml goes to vision.
    from ..engines import evidence_engine
    declared = evidence_engine.declared_kind(row.get("item") or "")
    return declared in (None, "image")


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
        # A blob that is missing or unreadable must not take the resolution down
        # with it. The evidence row and the encrypted file are two stores that
        # can drift apart - a restore, a botched cleanup, a half-finished upload -
        # and when they did, decryption raised FileNotFoundError from inside the
        # image stage and the whole run died with "Resolution could not complete".
        # One unreadable file is a gap in the evidence, which the engine already
        # knows how to handle; it is not a reason to abandon the case.
        if not blob.exists():
            yield None
            return
        try:
            raw = crypto.decrypt_bytes(blob.read_bytes())
        except Exception:
            yield None
            return
        try:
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




STATEMENT_ITEMS = ("customer_statement", "merchant_response")


def _read_statements(conn, case_id: str, rows: list[dict], bundle_row: dict) -> None:
    """Assess each party's written account for substance, and store the verdict.

    Stored on the evidence row like every other reading, so `scoring.score_item`
    stays a pure function of what is on the row and a re-score does not need the
    model again.
    """
    from ..ai import statement_reader

    if not statement_reader.available():
        return
    claim = bundle_row.get("description") or ""
    context = {k: bundle_row.get(k) for k in ("amount_at_risk", "merchant_name")}
    for r in rows:
        if r.get("item") not in STATEMENT_ITEMS:
            continue
        text = ((r.get("data") or {}).get("statement") or "").strip()
        if len(text) < 3:
            continue
        try:
            reading = statement_reader.read(
                text, party=(r.get("source") or "merchant"), claim=claim,
                context=context)
        except Exception:
            continue
        if not reading.ok:
            continue
        existing = db.jloads(r["ai_analysis_json"]) or {}
        existing["statement"] = reading.public()
        r["ai"] = existing
        conn.execute("UPDATE evidence SET ai_analysis_json=? WHERE id=?",
                     (db.jdumps(existing), r["id"]))
        audit.log(conn, "pipeline", "statement_read", "dispute", case_id,
                  after={"evidence_id": r["id"], "item": r["item"],
                         "substance": reading.substance,
                         "refuses_to_engage": reading.refuses,
                         "concedes": reading.concedes},
                  reason=reading.summary[:200])
    conn.commit()


def _announce_rejections(conn, case_id: str, bundle_row: dict) -> list[dict]:
    """Notify each party about evidence of theirs that was not counted.

    Reads `evidence_engine.rejection`, the same verdict the gate uses to decide
    whether a requirement is still outstanding, so the message and the
    outstanding list can never disagree.
    """
    from ..engines import evidence_engine
    from . import notifications

    rejected = []
    for r in db.q(conn, "SELECT id, item, source, ai_analysis_json FROM evidence "
                        "WHERE dispute_id=?", (case_id,)):
        row = dict(r)
        row["ai_analysis"] = db.jloads(row.get("ai_analysis_json"))
        why = evidence_engine.rejection(row)
        if not why:
            continue
        rejected.append({"evidence_id": row["id"], "item": row["item"],
                         "source": row["source"], **why})

    for d in rejected:
        try:
            notifications.emit(
                conn,
                "better_photo_needed" if d["source"] == "card_member" else "evidence_needed",
                bundle_row,
                f"The file you sent as \u201c{d['item'].replace('_', ' ')}\u201d "
                f"has not been counted: {d.get('detail')} "
                f"Please upload the correct one before your window closes.",
                action_url=f"/case/{case_id}")
        except Exception:
            pass
    if rejected:
        conn.commit()
    return rejected


def _close_intake(conn, case_id, dispute, cls, nm, collection, events, push):
    """End of intake: park the case and tell both parties what they owe.

    The two deadlines are different in kind and are described as such. The
    merchant's comes from the rulebook - retrieved per dispute, because Amex
    Merchant Regulations 5.5 sets 20 days generally but 10 for India and 5 for
    Argentina - and carries its citation. The card member's 24 hours is our own
    service policy and says so, because inventing a regulation to justify a
    product decision would be worse than the product decision.
    """
    import time as _time
    from ..engines import deadlines
    from . import audit, notifications

    t0 = _time.perf_counter()
    ctx = db.jloads(dispute.get("ctx_json")) or {}
    ctx.setdefault("network", dispute.get("network") or "AMEX")
    ctx.setdefault("jurisdiction", "IN")
    dl = deadlines.for_dispute(dispute, ctx)

    # The card member's clock starts HERE - when the request actually goes out -
    # not when the dispute was filed. Between those two moments the pipeline is
    # still classifying and working out what the case needs, and charging that
    # time to the customer means the window they are shown is not the window
    # they get. Stamped before the status change so the anchor exists for the
    # first reader of the new state.
    from . import clocks
    clocks.stamp(conn, case_id, "evidence_requested_at")
    conn.execute("UPDATE disputes SET status='AWAITING_EVIDENCE' WHERE id=?", (case_id,))
    conn.commit()
    dispute = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (case_id,)) or dispute
    dl = deadlines.for_dispute(dispute, ctx)

    owed = {"card_member": [], "merchant": []}
    for m in collection["missing"]:
        src = m.get("source") or "merchant"
        if src in owed:
            owed[src].append(m)

    def _list(items):
        return ", ".join(i["item"].replace("_", " ") for i in items[:5])

    if owed["card_member"]:
        notifications.emit(
            conn, "evidence_needed_cm", dispute,
            f"To review your dispute we need: {_list(owed['card_member'])}. "
            f"Please upload within {deadlines.CARD_MEMBER_HOURS} hours "
            f"(by {dl['card_member']['due_date']}) — condition evidence is only "
            f"useful while the item and packaging still exist.",
            action_url=f"/case/{case_id}")

    if owed["merchant"]:
        cite = dl["merchant"].get("citation")
        notifications.emit(
            conn, "evidence_needed", dispute,
            f"A dispute has been raised on this transaction. You must provide: "
            f"{_list(owed['merchant'])}. You have {dl['merchant']['window']} to "
            f"respond (by {dl['merchant']['due_date']})"
            + (f" — {cite}." if cite else "."),
            action_url=f"/case/{case_id}")

    audit.log(conn, "pipeline", "intake_completed", "dispute", case_id,
              after={"type": cls["type_code"], "reason_code": nm["reason_code"],
                     "required": collection["required_count"],
                     "already_on_file": collection["available_count"],
                     "card_member_due": dl["card_member"]["due"],
                     "merchant_due": dl["merchant"]["due"],
                     "merchant_window_basis": dl["merchant"]["basis"],
                     "merchant_window_citation": dl["merchant"].get("citation")},
              reason="Both parties asked for evidence; assessment waits for it")
    conn.commit()

    push("evidence_request", "Evidence Requested",
         f"{len(owed['card_member'])} item(s) from the card member (24h), "
         f"{len(owed['merchant'])} from the merchant "
         f"({dl['merchant']['window']}) — assessment starts when both are in",
         {"owed": {k: [i["item"] for i in v] for k, v in owed.items()},
          "deadlines": dl}, t0)

    return {"events": events, "phase": "intake", "classification": cls,
            "network_mapping": nm, "collection": collection, "deadlines": dl,
            "owed": {k: [i["item"] for i in v] for k, v in owed.items()},
            "decision": None, "explanation": None}


def run_pipeline_sync(conn, case_id: str, emit=None, phase: str = "all",
                      pace: bool = True):
    """Execute the pipeline synchronously. `emit(stage_event)` fires per stage.

    ``phase`` selects how much of it runs, because resolution is two acts
    separated by a wait for evidence (see services/intake.py):

      "intake"     stages 01-04 only. Classify, map the reason code, work out
                   what this dispute requires and record what is already on
                   file - then stop and ask both parties for the rest. This is
                   what filing triggers.
      "assessment" the whole thing. Stages 01-04 are cheap and deterministic
                   and are re-run so the assessment reads its own inputs rather
                   than trusting columns written minutes earlier by another
                   process; 05-12 then weigh the evidence and decide.
      "all"        the same as "assessment". The default, so every existing
                   caller - the SSE stream, the tests, scripts/resolve_seeded -
                   behaves exactly as before.
    """
    if phase not in ("all", "intake", "assessment"):
        raise ValueError(f"unknown phase {phase!r}")
    # STAGE_DELAY paces the stages so a viewer can follow them. That is right
    # for a background job someone is watching and wrong for a request someone
    # is waiting on, which is why `pace` exists.
    delay = config.STAGE_DELAY if pace else 0.0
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
    # Decided under the rules in force when the dispute was FILED, not the
    # rules that happen to be current when the pipeline runs.
    filed_at = bundle_row.get("filed_at")
    cls = classifier.run(bundle_row["description"],
                         bundle_row["dropdown_selection"], as_of=filed_at)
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
    required = evidence_engine.required_for(cls["type_code"], as_of=filed_at)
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

    # ================= INTAKE ENDS HERE ====================================
    # Everything above establishes WHAT THIS DISPUTE IS and what it needs.
    # Everything below WEIGHS EVIDENCE. Running the second half before both
    # parties have been asked for anything scores an empty case, which is how
    # every self-filed dispute used to end up escalated: not because the
    # evidence was inconclusive, but because none had been requested yet.
    if phase == "intake":
        return _close_intake(conn, case_id, bundle_row, cls, nm, collection,
                             events, push)

    # ---------------- 05 IMAGE ANALYSIS ------------------------------------
    t0 = time.perf_counter()
    image_results = []

    # The Stage A reference: what the item is SUPPOSED to look like. A seeded
    # product carries a listing image; a dispute filed free-text does not, and
    # `product_listing` is exactly the item the rules ask the merchant for. When
    # they supply it, use it - otherwise the merchant produces the evidence that
    # answers `item_identity` and the engine goes on reporting "no reference
    # image exists for this purchase".
    reference_path = product["listing_image"] if product else None
    _ref_ctx = None
    if not reference_path:
        listing = next((r for r in rows if r.get("item") == "product_listing"), None)
        if listing is not None:
            _ref_ctx = open_image_evidence(listing)
            reference_path = _ref_ctx.__enter__()

    # Clear analysis from rows this run will NOT look at. A stored ai_analysis_json
    # outlives the reason it was written: when routing changed so that a
    # photographed QC certificate stopped going to the damage model, the reading
    # it had already produced ("damaged, moderate") stayed on the row and the
    # decision engine went on reading it through _ai_flag. Stale inference is
    # worse than none - it is indistinguishable from a fresh result.
    for r in rows:
        if not is_image_evidence(r) and r.get("ai_analysis_json"):
            conn.execute("UPDATE evidence SET ai_analysis_json=NULL WHERE id=?", (r["id"],))
            r["ai_analysis_json"], r["ai"] = None, None
    conn.commit()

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
                image_path, reference_path,
                (product["reference_description"] if product else "") or "",
                product["name"] if product else "product",
                # What the customer says happened, so Stage B can report whether
                # the photograph actually shows that - a cracked screen claimed
                # and a scuffed corner photographed is a finding, not a match.
                claim=bundle_row.get("description") or None)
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
    if _ref_ctx is not None:
        _ref_ctx.__exit__(None, None, None)   # decrypted reference never outlives the stage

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
    # Documents are read CONCURRENTLY. Measured: document analysis averaged
    # 18.6s per file against 1.6s for a whole image analysis, because each
    # document is a hosted vision call transcribing a full page - almost all of
    # it waiting on the network. Four documents ran serially at ~75s, which is
    # most of the two minutes a case appeared to take. The reads are pure:
    # document_engine.analyse opens a file and calls a model, and every
    # database write below happens afterwards, on this thread, in the original
    # order - so the audit trail and the SSE events are unchanged.
    t0 = time.perf_counter()
    doc_rows = [r for r in rows
                if r["kind"] in ("document", "upload")
                and not (is_image_evidence(r) and r["item"] != "product_listing")]
    analyses: dict = {}
    if doc_rows:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(4, len(doc_rows))) as pool:
            futures = {r["id"]: pool.submit(document_engine.analyse, r, txn,
                                            product, shipment)
                       for r in doc_rows}
        for eid, fut in futures.items():
            try:
                analyses[eid] = fut.result()
            except Exception:
                analyses[eid] = {"available": False}

    doc_results = []
    for r in rows:
        # Image uploads are handled by the vision pipeline above; sending a
        # photograph through OCR finds no text and tells us nothing.
        #
        # product_listing is the exception, and it was a hole. It is declared
        # kind:image so it routes to vision, and vision then skips it because
        # it is the Stage A REFERENCE rather than evidence of condition - so
        # nothing looked at it at all. A warranty document uploaded into the
        # listing slot came back with no analysis on the row whatsoever and
        # scored the flat reliability for the item name, 0.55 MODERATE.
        # Reading it here does not damage-score it; it only asks whether the
        # file is a product listing.
        if r["kind"] not in ("document", "upload"):
            continue
        if is_image_evidence(r) and r["item"] != "product_listing":
            continue
        da = analyses.get(r["id"]) or {"available": False}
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
    # ---------------- 05f STATEMENT READING --------------------------------
    # A written account was scored on its item name and nothing else: every
    # merchant response 0.74, every card member statement 0.54, forever. So a
    # detailed rebuttal with a QC reference and "I wont provide any evidence"
    # carried identical weight. The one piece of evidence that is nothing but
    # language was the one piece no language model read.
    _read_statements(conn, case_id, rows, bundle_row)

    # Tell whoever sent unusable evidence, immediately, while they still have
    # time to send the right thing. Nobody can fix a problem nobody mentioned.
    #
    # This used to walk `doc_results` only, so it covered DOCUMENTS and not
    # PHOTOGRAPHS. A merchant who filed a QC record into the delivery slot was
    # told; a card member whose damage photo was a printed label was not - their
    # requirement quietly went back onto the outstanding list and the first they
    # knew of it was the deadline passing. Both are rejections and both are
    # read from the same verdict, so both are announced from one place.
    misfiled = _announce_rejections(conn, case_id, bundle_row)

    if doc_results:
        agree = sum(1 for d in doc_results if d["corroboration"] > 0)
        contra = sum(1 for d in doc_results if d["corroboration"] < 0)
        detail = (f"{len(doc_results)} document(s) read — {agree} corroborate the "
                  f"record, {contra} contradict it")
        if misfiled:
            detail += (f", {len(misfiled)} rejected "
                       f"({', '.join(d['item'].replace('_', ' ') for d in misfiled)})")
        push("document_analysis", "Document Analysis", detail,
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

    # A missed deadline is not a weak signal, it is a burden left undischarged,
    # and it has a direction the score cannot express. Applied here, after the
    # weighing and before the explanation, so the reasoning quotes the outcome
    # that actually stands. Integrity still outranks it below.
    from ..engines import deadline_outcome
    from . import clocks, intake as intake_svc
    _fresh = db.q1(conn, "SELECT * FROM disputes WHERE id=?", (case_id,)) or bundle_row
    _state = intake_svc.readiness(conn, _fresh)
    _override = deadline_outcome.evaluate(_state, dec["score"])
    if _override and _override["action"] != dec["action"]:
        if integ.get("flag"):
            # An integrity flag never auto-resolves, whatever the clock says.
            dec["deadline_outcome"] = {**_override, "applied": False,
                                       "withheld": "integrity flag raised"}
        else:
            dec["deadline_outcome"] = {**_override, "applied": True,
                                       "superseded": dec["action"]}
            dec["action"] = _override["action"]
            dec["rationale"] = _override["reason"]
            audit.log(conn, "pipeline", "deadline_outcome_applied", "dispute", case_id,
                      after={"rule": _override["rule"], "action": _override["action"],
                             "superseded": dec["deadline_outcome"]["superseded"]},
                      reason=_override["reason"])
    elif _override:
        dec["deadline_outcome"] = {**_override, "applied": False,
                                   "note": "scored action already matches"}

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
        if dec["action"] == "REQUEST_MORE_EVIDENCE" and collection.get("missing"):
            # The pipeline asking for more evidence goes through exactly the
            # same path as an analyst asking: named items, a fresh window for
            # each party asked, and a notification to each. Previously this
            # emitted one merchant-only message quoting the window from the
            # FILING date - so a card member who was the one being asked heard
            # nothing, and the merchant was quoted a deadline that had been
            # running since before the request existed.
            from . import evidence_requests
            wanted = {"card_member": [], "merchant": []}
            for m in collection["missing"]:
                party = m.get("source") or "merchant"
                if party in wanted:
                    wanted[party].append(m["item"])
            try:
                evidence_requests.open_request(
                    conn, case_id, wanted, by="pipeline",
                    note="Automatic assessment could not resolve the case on "
                         "the evidence held.")
            except ValueError:
                # An item the vocabulary does not know is a mapping bug, not a
                # reason to leave the parties uninformed.
                from ..engines import deadlines as _dl
                _win = _dl.for_dispute(bundle_row, ctx)["merchant"]
                owed = ", ".join(m["item"].replace("_", " ")
                                 for m in collection["missing"][:4])
                notifications.emit(conn, "evidence_needed", bundle_row,
                                   f"This dispute needs: {owed}. You have "
                                   f"{_win['window']} to respond "
                                   f"(by {_win['due_date']}).",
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
