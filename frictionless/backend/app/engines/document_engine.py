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
from ..ocr.verify import verify

# Bound on how much a document's contents may move its reliability. Kept in the
# same range as the existing +0.05 "verified" bonus: reading a document is
# corroboration, not proof, and must not swamp the source-based prior.
MAX_ADJUSTMENT = 0.08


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
        "policy": (f"Reliability is adjusted by at most +/-{MAX_ADJUSTMENT} based on whether the "
                   f"document's own contents agree with the transaction record. Reading a "
                   f"document is corroboration, not proof."),
    }
