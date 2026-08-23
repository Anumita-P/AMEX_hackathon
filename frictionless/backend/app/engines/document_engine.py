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
from ..ocr.fields import parse
from ..ocr.verify import MISMATCH, verify

# Bound on how much a document's contents may move its reliability. Kept in the
# same range as the existing +0.05 "verified" bonus: reading a document is
# corroboration, not proof, and must not swamp the source-based prior.
MAX_ADJUSTMENT = 0.08

# Claims are only read from text the OCR is confident about.
MIN_CLAIM_CONFIDENCE = 0.90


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
}


def misfiling(item: str, doc_type: str | None, readable: bool,
              char_count: int = 0) -> dict | None:
    """Is this document the kind of document it was filed as?

    Returns a description of the problem, or None when there is nothing to say.
    Only fires when the reader is CONFIDENT about a type that contradicts the
    slot - an unrecognised document is unhelpful, not wrong, and the party who
    sent it should not be accused of misfiling something the parser simply could
    not name.
    """
    expected = EXPECTED_DOC_TYPE.get(item)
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
                "detail": ("no text could be found in this file at all, so it is not "
                           "a " + item.replace("_", " ") + " - it may be a photograph")}
    if not readable:
        return {"problem": "unreadable",
                "detail": ("the text in this file could not be read reliably, so it "
                           "cannot be accepted as " + item.replace("_", " "))}
    if doc_type is None:
        return {"problem": "unrecognised",
                "detail": ("this file does not read as any recognised document type, "
                           "so it cannot be accepted as " + item.replace("_", " "))}
    if doc_type not in expected:
        return {"problem": "wrong_document",
                "detail": (f"this file reads as a {doc_type.replace('_', ' ')}, but it "
                           f"was submitted as {item.replace('_', ' ')}")}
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


def analyse(row: dict, transaction: dict | None, product: dict | None = None,
            shipment: dict | None = None) -> dict:
    """Extract, parse and cross-check one document evidence row."""
    path, raw, note = _plaintext_for(row)

    if raw is not None:
        # Write to a temp file only long enough for the extractor to read it,
        # then remove it. Nothing decrypted is persisted.
        import tempfile
        suffix = Path((row.get("data") or {}).get("original_filename") or ".pdf").suffix or ".pdf"
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as fh:
                fh.write(raw)
                tmp = Path(fh.name)
            extraction = ocr_extract.extract(tmp)
        finally:
            if tmp and tmp.exists():
                tmp.unlink()
    elif path is not None:
        extraction = ocr_extract.extract(path)
    else:
        return {"available": False, "reason": note, "adjustment": 0.0}

    fields = parse(extraction.text)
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
        "readable": extraction.confidence >= 0.93,
        "influences_score": True,
        # Whether the file is the kind of document it was filed as. A mis-filed
        # document is not weak evidence, it is NO evidence for the requirement it
        # was supposed to answer, and the party who sent it needs telling.
        "contradicted": contradicted,
        "misfiled": misfiling(row.get("item") or "", fields.doc_type,
                              extraction.confidence >= 0.93,
                              len(extraction.text or "")),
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
