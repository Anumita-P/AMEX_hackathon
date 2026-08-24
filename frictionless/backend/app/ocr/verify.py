"""Cross-check a document's contents against the transaction record.

This is the point of reading documents at all. Extracting text is not evidence;
extracted text that **agrees or disagrees with the record** is. An invoice
quoting an authorisation code that matches the transaction corroborates the
claim. One quoting a different amount contradicts it, and that is worth more
than any similarity score.

Every check is an exact comparison a human can repeat, and every result carries
the two values compared, so an analyst never has to trust a verdict - they can
see the pair.

Advisory by design: this returns findings, not decisions. The decision engine
owns outcomes, as everywhere else in this system.
"""
from __future__ import annotations

import re

from dataclasses import dataclass, field

MATCH, MISMATCH, ABSENT = "match", "mismatch", "not_present"

# Identifiers this system minted for itself, which no document will ever carry.
# Intake generates ids of the form P-N<hex> / T-N<hex> / M-N<hex> for a purchase
# it has no real record of, and a SKU built from one of those is a placeholder,
# not a catalogue code. Comparing a document against it can only ever produce a
# false contradiction, so such a record counts as ABSENT - which is the honest
# reading: we do not know the SKU, so the document cannot disagree with it.
_MINTED = re.compile(r"(?:^|-)[PTM]-N[0-9A-F]{6,}$", re.I)


def is_placeholder(value: str | None) -> bool:
    return bool(value) and bool(_MINTED.search(value.strip()))


@dataclass
class Check:
    name: str
    result: str
    document_value: object = None
    record_value: object = None
    detail: str = ""


@dataclass
class Verification:
    checks: list = field(default_factory=list)
    matched: int = 0
    mismatched: int = 0
    corroboration: float = 0.0     # -1 contradicts .. +1 corroborates
    summary: str = ""


# Below this mean OCR confidence, extracted values are not trusted to assert
# either agreement or disagreement. Measured on synthesised receipts degraded to
# mimic phone photographs (scripts/ocr_pressure_test.py, n=48):
#
#   clean / light / moderate   confidence 0.969-0.988   field accuracy 100%
#   heavy                      confidence 0.857-0.893   amount 42%, SKU 33%
#
# The two ranges do not overlap, so a threshold between them separates reliable
# extraction from unreliable cleanly. Without it the failure is silent and
# dangerous: at heavy degradation the extractor still returned a value EVERY
# time, and that value was wrong more than half the time. A wrong amount
# asserted confidently against a transaction record is worse than no reading.
MIN_OCR_CONFIDENCE = 0.93


def verify(fields, transaction: dict | None, product: dict | None = None,
           shipment: dict | None = None, ocr_confidence: float | None = None) -> Verification:
    v = Verification()

    # Exact methods (PDF text layer, SVG text nodes) report confidence 1.0 and
    # are unaffected; this gate only ever bites on the OCR path.
    unreliable = ocr_confidence is not None and ocr_confidence < MIN_OCR_CONFIDENCE
    txn = transaction or {}
    prod = product or {}
    ship = shipment or {}

    anchored = getattr(fields, "anchored", set())

    def add(name, result, dv=None, rv=None, detail=""):
        # A MISMATCH is a strong claim: it says the document disagrees with the
        # record. Only assert it when the value was read from a printed label.
        # A loose pattern that happened to match some hyphenated code is not
        # grounds to call a valid document contradictory - that produced
        # confident false contradictions against shipping records and email
        # threads that simply never mention a SKU.
        if unreliable and result in (MATCH, MISMATCH):
            result, detail = ABSENT, (
                f"text quality too low to rely on (OCR confidence "
                f"{ocr_confidence:.2f} < {MIN_OCR_CONFIDENCE}); better image requested")
        if result == MISMATCH and name not in anchored:
            result, detail = ABSENT, (
                f"{name} not found in a labelled field; a loose pattern match is "
                f"not treated as a contradiction")
        v.checks.append(Check(name, result, dv, rv, detail))

    # --- amount --------------------------------------------------------------
    amount = txn.get("amount_inr")
    if amount and fields.amounts:
        if any(abs(a - float(amount)) < 0.01 for a in fields.amounts):
            add("amount", MATCH, fields.amounts[0], amount,
                "document total equals the transaction amount")
        else:
            add("amount", MISMATCH, fields.amounts[0], amount,
                f"document shows {fields.amounts[0]:,.2f}, the transaction was {float(amount):,.2f}")
    else:
        add("amount", ABSENT, None, amount)

    # --- authorisation code --------------------------------------------------
    auth = (txn.get("auth_code") or "").upper()
    # Compare case-INSENSITIVELY. The record is upper-cased here but the value
    # read off the page is not, so "SKU-P-N2fc9e3" printed on a correct document
    # was reported as contradicting "SKU-P-N2FC9E3" on the order - identical
    # strings, a confident MISMATCH, and corroboration driven to -1.00 against a
    # merchant who had supplied exactly the right paperwork.
    doc_auth = [a.upper() for a in fields.auth_codes]
    if auth and fields.auth_codes:
        add("auth_code", MATCH if auth in doc_auth else MISMATCH,
            fields.auth_codes[0], auth,
            "authorisation code on the document matches the transaction"
            if auth in doc_auth else "authorisation code does not match")
    else:
        add("auth_code", ABSENT, None, auth or None)

    # --- SKU -----------------------------------------------------------------
    sku = (prod.get("sku") or "").upper()
    if is_placeholder(sku):
        sku = ""          # a minted placeholder is not a record to contradict
    doc_skus = [k.upper() for k in fields.skus]
    if sku and fields.skus:
        add("sku", MATCH if sku in doc_skus else MISMATCH, fields.skus, sku,
            "the SKU on the document is the one that was ordered" if sku in doc_skus
            else f"document lists {', '.join(fields.skus)}; the order was {sku}")
    else:
        add("sku", ABSENT, None, sku or None)

    # --- tracking number -----------------------------------------------------
    track = (ship.get("tracking_no") or "").upper()
    if track and fields.tracking:
        add("tracking_no", MATCH if track in [t.upper() for t in fields.tracking] else MISMATCH,
            fields.tracking, track)
    else:
        add("tracking_no", ABSENT, None, track or None)

    # --- refund settlement ---------------------------------------------------
    # This one derives a decision-relevant fact from the merchant's OWN document
    # rather than from a flag somebody set by hand in the database.
    if fields.refund_status:
        pending = "pending" in fields.refund_status or "initiated" in fields.refund_status
        add("refund_settlement", MISMATCH if pending else MATCH,
            fields.refund_status, None,
            "the merchant's own confirmation says the refund was initiated but not "
            "settled - the credit-not-processed standard is not met"
            if pending else "the document states the credit was posted")

    v.matched = sum(1 for c in v.checks if c.result == MATCH)
    v.mismatched = sum(1 for c in v.checks if c.result == MISMATCH)
    decided = v.matched + v.mismatched
    v.corroboration = round((v.matched - v.mismatched) / decided, 2) if decided else 0.0

    if unreliable:
        v.summary = (f"document image too degraded to read reliably (OCR confidence "
                     f"{ocr_confidence:.2f}); a clearer photograph is required")
    elif not decided:
        v.summary = "no checkable field appeared in both the document and the record"
    elif v.mismatched:
        v.summary = (f"{v.mismatched} field(s) contradict the record "
                     f"({', '.join(c.name for c in v.checks if c.result == MISMATCH)})")
    else:
        v.summary = (f"{v.matched} field(s) corroborate the record "
                     f"({', '.join(c.name for c in v.checks if c.result == MATCH)})")
    return v
