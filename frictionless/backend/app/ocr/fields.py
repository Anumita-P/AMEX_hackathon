"""Pull checkable facts out of extracted document text.

Deliberately regex, not an LLM. Every field here is a token that must match a
record exactly - an authorisation code, a SKU, an amount, a tracking number.
Asking a language model to read them adds a way to be confidently wrong about a
string that either matches or does not, and removes the audit trail. Where
judgement is genuinely needed (a policy clause, a free-text email) retrieval and
citation handle it; here, exactness is the whole point.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# The currency token needs a word boundary and the value needs a leading DIGIT.
# Without either, "corner protectors, foam on all six faces" matched: the "rs,"
# inside "protectors," read as a Rupee symbol and the capture group took the
# bare comma, which then crashed float("") and took the whole document parse
# down with it. A malformed page must degrade to "no amount found", never to an
# exception - this runs inside the resolution pipeline.
AMOUNT_RE = re.compile(r"(?:\bINR\b|\bRs\.?|₹)\s*(\d[\d,]*(?:\.\d{2})?)", re.I)
AUTH_RE = re.compile(r"\bAUTH[-\s]?([A-Z0-9]{4,})\b", re.I)
# Label-anchored first. A bare "2+ hyphenated groups" pattern matched document
# reference numbers as product codes - INV-EM-99281-SYN read as a SKU and
# EM-99281-SYN as a tracking number - which produced confident MISMATCHes
# against a perfectly valid invoice. Anchoring on the printed label is both more
# accurate and more auditable: the extracted value can be pointed at on the page.
# Segments after the first may be a SINGLE character. Requiring two rejected
# "SKU-P-N2fc9e3" - the format this system's own intake generates - so a
# document printing the correct SKU under a correct label was read as having no
# SKU at all, and could never corroborate or contradict the order. Real
# catalogue codes do the same thing ("ELM-A-22", "SM-G-A22").
SKU_LABELLED_RE = re.compile(
    r"(?:sku|item\s*code|model|product\s*code)\s*[:\-|]?\s*([A-Z0-9]{2,}(?:-[A-Z0-9]+){1,})", re.I)
TRACK_LABELLED_RE = re.compile(
    r"(?:tracking(?:\s*(?:no\.?|number))?|awb|consignment)\s*[:\-|]?\s*([A-Z0-9]{4,}(?:-[A-Z0-9]+)*)", re.I)
# Fallback only: hyphenated code appearing right after a product name line.
SKU_RE = re.compile(r"\b([A-Z]{2,}(?:-[A-Z0-9]{2,}){2,})\b")
# Document reference prefixes that are NOT product or tracking codes.
DOC_REF_PREFIXES = ("INV", "SHIP", "RF", "POL", "QC", "BK", "STMT")
DATE_RE = re.compile(r"\b(\d{1,2}\s+[A-Z][a-z]{2}\s+20\d{2})\b")
ORDER_RE = re.compile(r"\b([A-Z]{2,3}-\d{4,})\b")
REFUND_STATUS_RE = re.compile(
    r"(initiated\s*[-–]\s*settlement\s*pending|settlement\s*pending|"
    r"credit\s*posted|settled|refund\s*(?:not\s*)?processed)", re.I)


@dataclass
class Fields:
    amounts: list = field(default_factory=list)
    auth_codes: list = field(default_factory=list)
    skus: list = field(default_factory=list)
    tracking: list = field(default_factory=list)
    dates: list = field(default_factory=list)
    order_refs: list = field(default_factory=list)
    refund_status: str | None = None
    doc_type: str | None = None
    is_synthetic_watermarked: bool = False
    # Which values came from a printed label ("SKU: X") rather than from the
    # loose fallback pattern. Only label-anchored values may be used to assert a
    # CONTRADICTION - a loose regex finding some hyphenated code is weak
    # evidence that a value is present, and no evidence at all that the
    # document disagrees with the record.
    anchored: set = field(default_factory=set)


# Document type phrases. Two rules learned the hard way, both from one file:
#
#   A genuine ElectroMart return policy was typed `delivery_record` and thrown
#   out as mis-filed - zeroing a fifth of the decision - because
#     * the bare word "delivery" matched inside "within 7 days of delivery", and
#     * it sat earlier in the list than "return policy", and the first hit won.
#   Meanwhile "return policy" never matched at all, because OCR had run the
#   heading together as "RETURNPOLICY".
#
# So: phrases must be SPECIFIC (never a lone common noun), matching ignores
# spacing, and the LONGEST match wins rather than the first listed.
DOC_TYPES = [
    ("tax invoice", "invoice"), ("invoice", "invoice"),
    ("return policy", "return_policy"), ("returns policy", "return_policy"),
    ("refund policy", "return_policy"),
    ("proof of delivery", "delivery_record"),
    ("delivery confirmation", "delivery_record"),
    ("delivery record", "delivery_record"), ("delivery note", "delivery_record"),
    ("shipping record", "shipping_record"), ("shipping manifest", "shipping_record"),
    ("refund confirmation", "refund_confirmation"),
    ("quality control", "qc_record"), ("qc checklist", "qc_record"),
    ("inspection certificate", "qc_record"),
    ("pre-dispatch inspection", "qc_record"),
    ("pre-shipment inspection", "qc_record"),
    ("booking confirmation", "booking_record"),
    ("settlement report", "settlement_report"),
    ("catalogue", "catalogue"),
]


def _money(s: str) -> float | None:
    """Parse a captured amount, or None if it is not a number after all.

    Belt and braces alongside the tightened AMOUNT_RE: whatever a future regex
    change or a strange OCR reading hands this function, a document that cannot
    be parsed must produce no amount rather than an exception.
    """
    try:
        return float(s.replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def parse(text: str) -> Fields:
    low = text.lower()
    f = Fields()
    f.amounts = sorted({a for a in (_money(m) for m in AMOUNT_RE.findall(text))
                        if a is not None}, reverse=True)
    f.auth_codes = sorted({f"AUTH-{m.upper()}" for m in AUTH_RE.findall(text)})
    skus = set(SKU_LABELLED_RE.findall(text))
    if skus:
        f.anchored.add("sku")
    else:
        # Fall back to the loose pattern, but drop anything that looks like a
        # document reference rather than a product code.
        skus = {m for m in SKU_RE.findall(text)
                if not m.split("-")[0].upper() in DOC_REF_PREFIXES}
    f.skus = sorted(skus)
    f.tracking = sorted(set(TRACK_LABELLED_RE.findall(text)))
    if f.tracking:
        f.anchored.add("tracking_no")
    # amount and auth code patterns are unambiguous (currency prefix, AUTH-)
    if f.amounts:
        f.anchored.add("amount")
    if f.auth_codes:
        f.anchored.add("auth_code")
    f.dates = DATE_RE.findall(text)
    f.order_refs = sorted(set(ORDER_RE.findall(text)))
    m = REFUND_STATUS_RE.search(text)
    f.refund_status = m.group(1).strip().lower() if m else None
    if f.refund_status:
        # An explicit status phrase ("initiated - settlement pending") is a
        # specific pattern, not a loose one, so it may assert a contradiction.
        # This is the credit-not-processed (BA-04) signal, read from the
        # merchant's own confirmation instead of a hand-set database flag.
        f.anchored.add("refund_settlement")
    # Longest match wins, and spacing is ignored on both sides. First-match-wins
    # let a lone "delivery" inside "within 7 days of delivery" beat the actual
    # heading, and exact spacing meant "RETURNPOLICY" - how OCR rendered the
    # title - matched nothing at all.
    squashed = re.sub(r"[^a-z0-9]+", "", low)
    hits = [(needle, kind) for needle, kind in DOC_TYPES
            if needle in low or re.sub(r"[^a-z0-9]+", "", needle) in squashed]
    if hits:
        f.doc_type = max(hits, key=lambda h: len(h[0]))[1]
    # The demo corpus watermarks every document. Detecting it keeps the system
    # from ever presenting synthetic evidence as if it were genuine.
    f.is_synthetic_watermarked = "synthetic demo document" in low
    return f
