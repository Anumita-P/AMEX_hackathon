"""Layer 5b: document understanding.

Eighteen of the twenty-three configured dispute types need no photograph at
all - they turn on invoices, refund confirmations, delivery receipts, booking
records and email threads. Until now the system stored those documents and
never opened one: scoring assigned them a flat reliability by item name, so a
refund confirmation that contradicted the transaction scored exactly the same
as one that corroborated it.

This reads them, extracts the checkable fields, and compares those fields to
the transaction record. The output is not "what the document says" - it is
whether the document AGREES with what we already know, which is the part that
carries evidential weight.

Encrypted uploads are handled too. Receipts uploaded through the portal are
Fernet-encrypted at rest and were previously write-only: stored, never read
again. They are now decrypted **in memory** for extraction and the plaintext is
discarded; nothing unencrypted is ever written back to disk.
"""
from __future__ import annotations

from pathlib import Path

from .. import config
from ..ocr import extract as ocr_extract
from ..ocr import gemini_reader
from ..ocr.fields import parse
from ..ocr.verify import MISMATCH, verify

# Bound on how much a document's contents may move its reliability. Kept in the
# same range as the existing +0.05 "verified" bonus: reading a document is
# corroboration, not proof, and must not swamp the source-based prior.
MAX_ADJUSTMENT = 0.08

# Claims are only read from text the OCR is confident about.
MIN_CLAIM_CONFIDENCE = 0.90

# The model-read path reports its own confidence in the transcription. Below
# this the reading is unusable rather than weak - acting on text nobody can
# vouch for is how a dispute gets decided on a misread number.
GEMINI_MIN_CONFIDENCE = 0.55


def _plaintext_for(row: dict) -> tuple[Path | None, bytes | None, str]:
    """Resolve an evidence row to something extractable.

    Returns (path, in_memory_bytes, note). Encrypted uploads come back as bytes
    so the plaintext never touches disk.
    """
    if row.get("kind") == "upload":
        blob = config.SECURE_EVIDENCE_DIR / f"{row['id']}.enc"
        if not blob.exists():
            return None, None, "encrypted upload not found in the secure store"
        try:
            from ..services import crypto
            return None, crypto.decrypt_bytes(blob.read_bytes()), "decrypted in memory"
        except Exception as exc:
            return None, None, f"could not decrypt: {type(exc).__name__}"
    fs = config.asset_fs_path(row.get("asset_path"))
    if fs is None:
        return None, None, "no document file on disk"
    return Path(fs), None, ""


# What a document filed under each evidence item should turn out to BE.
#
# The engine already reads a document's own type ("tax invoice", "proof of
# delivery", "return policy") and then ignored it. A photograph uploaded into the
# return-policy slot was read at 0.984 confidence, typed `delivery_record`, and
# scored 0.65 - the flat base reliability for "return_policy" - exactly the same
# as a genuine policy. Nothing checked that the file was the thing it was filed
# as, so the item type alone decided the score and the models may as well not
# have run.
EXPECTED_DOC_TYPE = {
    "return_policy": {"return_policy"},
    "merchant_packaging_qc": {"qc_record"},
    "merchant_qc_record": {"qc_record"},
    "delivery_confirmation": {"delivery_record", "shipping_record"},
    "shipping_record": {"shipping_record", "delivery_record"},
    "invoice": {"invoice"},
    "receipt_or_invoice": {"invoice"},
    "merchant_receipt": {"invoice"},
    "booking_record": {"booking_record"},
    "merchant_catalogue": {"catalogue"},
    "merchant_refund_confirmation": {"refund_confirmation"},
    "settlement_status": {"settlement_report"},
    # A listing is a catalogue page or a product photograph. It is the Stage A
    # reference, so it is never damage-scored - which meant nothing checked it
    # at all, and a warranty document dropped into the slot scored the flat
    # reliability for "product_listing" with no analysis on the row whatsoever.
    "product_listing": {"catalogue", "product_listing", "photograph_of_goods"},
    # The reader is no longer asked whether a file fits its slot - it is asked
    # only what the file IS - so every item that can be checked needs an entry
    # here. An item with no entry is not checked at all, which is the same
    # position it was in before, but it should be a deliberate gap rather than
    # an accidental one.
    "signature_proof": {"delivery_record", "shipping_record", "proof_of_delivery"},
    "proof_of_delivery": {"delivery_record", "shipping_record", "proof_of_delivery"},
    "communication_history": {"screenshot_of_chat", "email_thread", "correspondence"},
    "cancellation_proof": {"cancellation_record", "correspondence", "email_thread"},
    "cancellation_record": {"cancellation_record", "correspondence", "email_thread"},
    "authorization_record": {"authorization_record", "settlement_report"},
    "authorization_records": {"authorization_record", "settlement_report"},
    "checkin_record": {"booking_record", "checkin_record", "attendance_record"},
    "warranty_terms": {"warranty_terms"},
}


def _not_the_right_file(item: str) -> str:
    """What the party is told when a file is not what was asked for.

    Deliberately short and identical whatever went wrong. The reader's account
    of what the file actually IS - "a photograph of a damaged phone", "a
    Warranty and Policy Terms" - is useful to an analyst and is kept on the
    record in `reads_as` and `technical`, but reading it back to the person who
    uploaded it tells them about their mistake instead of about the fix. They
    need one thing: this is not the document we asked for, send that one.
    """
    return (f"This is not the {item.replace('_', ' ')} we asked for. "
            f"Please upload the correct file.")


def expected_types(item: str) -> set[str]:
    """Document types that satisfy this requirement.

    Derived, not hand-listed. The table below carries genuine SYNONYMS - the
    other words a document of this kind goes by - but the obvious ones have to
    come from the item itself, or the check is only as good as somebody's
    memory.

    A merchant uploaded a real delivery confirmation. The reader typed it
    `delivery_confirmation`, which is exactly right, and it was rejected -
    because the hand-written set for that item held `delivery_record` and
    `shipping_record` and nobody had thought to add the obvious one. A correct
    file turned away because the model's word for it was not on a list is the
    definition of a brittle check.

    So the set is: the item's own name, every alias the evidence vocabulary
    already records for it, and the curated synonyms. The alias families live in
    evidence_rules.yaml, which an analyst maintains, so widening this does not
    mean editing Python.
    """
    from .evidence_engine import _alias_index

    names = set(EXPECTED_DOC_TYPE.get(item) or set())
    if not names:
        return set()          # unlisted items stay unchecked, deliberately
    names.add(item)
    names |= _alias_index().get(item, set())
    return names


def misfiling_from_reading(item: str, reading) -> dict | None:
    """The model-read equivalent of ``misfiling``.

    The phrase table below could only ask "does this literal string appear?".
    The reader is asked the real question - "is this file a reasonable instance
    of the requested item?" - and answers with a sentence the uploader can act
    on. A verdict from a model that read the whole page replaces a substring
    test that read a keyword list.
    """
    if reading.confidence < GEMINI_MIN_CONFIDENCE:
        return {"problem": "unreadable",
                "detail": (f"This file could not be read clearly enough to accept as "
                           f"{item.replace('_', ' ')}. Please upload a clearer copy."),
                "technical": f"read at {reading.confidence:.0%} confidence",
                "read_by": reading.method}
    if not reading.is_document:
        return {"problem": "not_a_document",
                "detail": _not_the_right_file(item),
                "technical": (reading.accept_reason
                              or "the file is a photograph rather than a document"),
                "read_by": reading.method}
    label = reading.doc_type_label or (reading.doc_type or "").replace("_", " ")

    # Two questions, and only one of them is a judgement. What kind of document
    # this is, is a fact about the page, and the reader answers it without being
    # told which slot the file went into - because when it WAS told, the slot
    # moved the answer. Whether that kind satisfies this requirement is a
    # decision about a requirement, and it is made here, against a table a
    # person can read and argue with.
    #
    # `reading.accepted` is therefore not consulted for the slot: the reader was
    # never asked about the slot. A warranty correctly typed warranty_terms
    # cannot satisfy return_policy however agreeable the model is about it.
    expected = expected_types(item)
    if expected and reading.doc_type and reading.doc_type not in expected:
        return {"problem": "wrong_document",
                "detail": _not_the_right_file(item),
                "technical": f"reads as a {label}",
                "reads_as": reading.doc_type,
                "read_by": reading.method}
    return None


def misfiling(item: str, doc_type: str | None, readable: bool,
              char_count: int = 0) -> dict | None:
    """Is this document the kind of document it was filed as?

    Returns a description of the problem, or None when there is nothing to say.
    Only fires when the reader is CONFIDENT about a type that contradicts the
    slot - an unrecognised document is unhelpful, not wrong, and the party who
    sent it should not be accused of misfiling something the parser simply could
    not name.
    """
    expected = expected_types(item)
    if not expected:
        return None
    # Nothing at all was read. A passport photograph uploaded into the
    # return-policy slot came back char_count=0, confidence=0.0, doc_type=None -
    # the reader said as plainly as it can that this is not a document - and the
    # item still scored 0.65, the flat reliability for "return_policy", because
    # the score was taken from the item's NAME and the reading was never
    # consulted.
    if char_count == 0:
        return {"problem": "not_a_document",
                "detail": _not_the_right_file(item),
                "technical": "no text could be found in the file at all"}
    if not readable:
        return {"problem": "unreadable",
                "detail": (f"This file could not be read clearly enough to accept as "
                           f"{item.replace('_', ' ')}. Please upload a clearer copy."),
                "technical": "the text could not be read reliably"}
    if doc_type is None:
        return {"problem": "unrecognised",
                "detail": _not_the_right_file(item),
                "technical": "does not read as any recognised document type"}
    if doc_type not in expected:
        return {"problem": "wrong_document",
                "detail": _not_the_right_file(item),
                "technical": f"reads as a {doc_type.replace('_', ' ')}",
                "reads_as": doc_type}
    return None


def _read_claims(row: dict, extraction):
    """Ask the document the questions this evidence item exists to answer."""
    from ..ocr import claims as claim_reader

    if extraction.confidence < MIN_CLAIM_CONFIDENCE:
        return None          # do not interpret text we could not read reliably
    try:
        return claim_reader.read(row.get("item") or "", extraction.text)
    except Exception:
        return None


def _context_for(transaction: dict | None, product: dict | None,
                 shipment: dict | None) -> dict:
    """The handful of record values a document can be checked against."""
    t, p, s = transaction or {}, product or {}, shipment or {}
    return {k: v for k, v in {
        "merchant": t.get("merchant_name") or p.get("merchant_name"),
        "product": p.get("name") or t.get("description"),
        "sku": p.get("sku"),
        "amount": t.get("amount"),
        "currency": t.get("currency"),
        "transaction_date": t.get("transacted_at") or t.get("date"),
        "order_reference": t.get("order_ref") or t.get("id"),
        "tracking_number": s.get("tracking_no"),
    }.items() if v not in (None, "")}


def analyse(row: dict, transaction: dict | None, product: dict | None = None,
            shipment: dict | None = None) -> dict:
    """Extract, parse and cross-check one document evidence row.

    Two readers, in order of what they can actually do:

    * the vision model, which reads a photographed page in reading order and
      judges what it is;
    * RapidOCR plus the phrase table, kept as the offline fallback so a missing
      key or a dead network degrades this stage instead of failing the dispute.

    Whichever ran is named in the result, so nothing can claim a model read a
    document when it did not.
    """
    path, raw, note = _plaintext_for(row)

    item = row.get("item") or ""
    context = _context_for(transaction, product, shipment)

    def _read_both(target: Path):
        """Extract locally, then ask the model the question it is good at.

        Order matters, and it is not "model first". The local extractor is
        EXACT for the formats it handles - an SVG's text nodes and a PDF's text
        layer are the document, not an approximation of it - while the vision
        model cannot render SVG at all. Sending one anyway produced the worst
        possible outcome: the model truthfully reported "no readable text", and
        that verdict overrode a local read of 734 characters, refusing a
        perfectly valid return policy.

        So: extract first. If the file is something the model can actually see,
        let it look. If it is not, but we have exact text, send the TEXT for
        typing - the judgement about what a document IS is still the model's
        job, it just does not need to squint at markup to make it.
        """
        extraction = ocr_extract.extract(target)
        reading = None
        if gemini_reader.available():
            try:
                if gemini_reader.can_see(target):
                    out = gemini_reader.read(target, item, context)
                elif extraction.char_count >= 20:
                    out = gemini_reader.read_text(extraction.text, item, context)
                else:
                    out = None
                reading = out if (out is not None and out.ok) else None
            except Exception:
                reading = None            # a reader must never fail a dispute

        # A model that came back with nothing while the local reader got a full
        # page did not see the file. Its verdict is not evidence about the
        # document and must not be allowed to reject it.
        if (reading is not None and not (reading.text or "").strip()
                and extraction.char_count >= 40):
            reading = None
        return reading, extraction

    if raw is not None:
        # Write to a temp file only long enough for the readers to open it, then
        # remove it. Nothing decrypted is persisted.
        import tempfile
        suffix = Path((row.get("data") or {}).get("original_filename") or ".pdf").suffix or ".pdf"
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as fh:
                fh.write(raw)
                tmp = Path(fh.name)
            reading, extraction = _read_both(tmp)
        finally:
            if tmp and tmp.exists():
                tmp.unlink()
    elif path is not None:
        reading, extraction = _read_both(path)
    else:
        return {"available": False, "reason": note, "adjustment": 0.0}

    # The model transcribes in reading order; OCR returns detection-ordered
    # fragments. When the model read the page, its text is what the field
    # parsers and claim readers see, because "quality control" split across two
    # out-of-order boxes is exactly the failure this replaces.
    if reading is not None and reading.text:
        extraction = ocr_extract.Extraction(
            text=reading.text, method=reading.method,
            confidence=reading.confidence, char_count=len(reading.text),
            note=f"read by {reading.model} in {reading.latency_ms} ms",
            blocks=reading.text.splitlines())

    fields = parse(extraction.text)
    # Type comes from the reader's judgement about the whole page when one ran.
    if reading is not None and reading.doc_type:
        fields.doc_type = reading.doc_type
    checks = verify(fields, transaction, product, shipment,
                    ocr_confidence=extraction.confidence)

    # Corroboration is in [-1, +1]; scale it into a bounded reliability nudge.
    adjustment = round(MAX_ADJUSTMENT * checks.corroboration, 3)

    # A CONTRADICTION is not weak corroboration - it is a different kind of
    # finding, and it was being treated as a rounding error. Measured: a document
    # whose label-anchored SKU names a different product than the order moved the
    # final score by +0.012, because MAX_ADJUSTMENT caps any reading at 0.08 and
    # the strength it adjusts is barely consumed downstream. "This document names
    # a different product" is not a matter of degree, so it is now a verdict on
    # the item, handled exactly like a mis-filed document: not counted, and the
    # right one requested.
    contradictions = [c for c in checks.checks if c.result == MISMATCH]
    contradicted = ({
        "problem": "contradicts_record",
        "fields": [c.name for c in contradictions],
        "detail": "; ".join(c.detail for c in contradictions if c.detail)[:200]
        or (f"the {', '.join(c.name for c in contradictions)} on this document does "
            f"not match the transaction record"),
    } if contradictions else None)

    return {
        "available": True,
        "method": extraction.method,
        "extraction_confidence": extraction.confidence,
        "char_count": extraction.char_count,
        "note": note or extraction.note,
        "doc_type": fields.doc_type,
        "synthetic_watermark": fields.is_synthetic_watermarked,
        "fields": {
            "amounts": fields.amounts[:3], "auth_codes": fields.auth_codes,
            "skus": fields.skus, "tracking": fields.tracking,
            "dates": fields.dates[:3], "refund_status": fields.refund_status,
        },
        "checks": [c.__dict__ for c in checks.checks],
        "matched": checks.matched,
        "mismatched": checks.mismatched,
        "corroboration": checks.corroboration,
        "summary": checks.summary,
        "adjustment": adjustment,
        # A model transcription in reading order is trustworthy at a lower
        # number than a mean over OCR box scores; they are not the same scale.
        "readable": (extraction.confidence >= GEMINI_MIN_CONFIDENCE
                     if reading is not None else extraction.confidence >= 0.93),
        "read_by": (f"{reading.model} ({reading.via})" if reading is not None
                    else f"{extraction.method} (local)"),
        "reader_mode": "real" if reading is not None else "fallback",
        "accept_reason": (reading.accept_reason if reading is not None else ""),
        "doc_type_label": (reading.doc_type_label if reading is not None else ""),
        "model_fields": (reading.fields if reading is not None else {}),
        "influences_score": True,
        # Whether the file is the kind of document it was filed as. A mis-filed
        # document is not weak evidence, it is NO evidence for the requirement it
        # was supposed to answer, and the party who sent it needs telling.
        "contradicted": contradicted,
        "misfiled": (misfiling_from_reading(item, reading) if reading is not None
                     else misfiling(item, fields.doc_type,
                                    extraction.confidence >= 0.93,
                                    len(extraction.text or ""))),
        # What the document SAYS, tested claim by claim against its own
        # sentences. Until this existed the layer read identifiers and nothing
        # else, so a delivery note recording "left at door, unattended, carton
        # crushed on arrival" scored exactly the same as one recording "signed
        # for in person, sealed, no damage".
        "claims": (reading.public() if (reading := _read_claims(row, extraction)) else None),
        "policy": (f"Reliability is adjusted by at most +/-{MAX_ADJUSTMENT} based on whether the "
                   f"document's own contents agree with the transaction record. Reading a "
                   f"document is corroboration, not proof."),
    }
