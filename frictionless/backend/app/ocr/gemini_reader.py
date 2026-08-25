"""Read an evidence document with a vision model, and say what it is.

This replaces two things that were doing a job they could not do:

1. **RapidOCR as the reader.** It reads accurately but returns detected boxes in
   detection order, not reading order. A merchant QC record photographed at an
   angle came back as 'CONTROL', 'QUALITY C', 'MERCHANT' - correct glyphs, three
   fragments, wrong order, one word split mid-token.

2. **A phrase table as the typer.** ``fields.DOC_TYPES`` asked whether the
   literal string "quality control" appeared in the joined text. After (1) it did
   not, so a real QC record typed as None and was refused as "not a recognised
   document type" - at OCR confidence 0.977. The document was never the problem.

The model reads the whole page and answers the question the engine actually
needs answered: *is this the document it was filed as, and what does it say about
the transaction?* Type is a judgement about a document, not a substring test.

What is deliberately NOT here
-----------------------------
No decision. The reader reports what the document is and what it contains; the
scoring and decision engines are untouched, local and auditable. A model that
could both read the evidence and decide the case would make the audit trail
decorative.

The ``accepted`` verdict is the model's answer to a question about *this* item,
so adding a new evidence item requires no new entry in any table - which is what
made the old path brittle.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from ..ai import cache, gemini

# The reader is asked to place its own confidence in the transcription. Below
# this the reading is treated as unusable rather than as weak evidence: a
# half-read document invites the engine to act on text nobody can vouch for.
MIN_READ_CONFIDENCE = float(os.environ.get("DOC_MIN_CONFIDENCE", "0.55"))

# Formats the vision model can actually rasterise. SVG is NOT one of them, and
# sending it anyway is worse than useless: the model receives markup it cannot
# render, truthfully reports "no readable text", and that verdict then overrides
# a local extractor that had read the file perfectly. Measured on this repo's
# own demo documents - `doc_return_policy.svg` extracted 734 characters locally
# and was refused as "does not contain any text or return policy details".
RASTERISABLE = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif",
                ".tiff", ".pdf"}


def can_see(path: str | Path) -> bool:
    """Can the vision model actually look at this file?"""
    return Path(path).suffix.lower() in RASTERISABLE

SYSTEM = (
    "You are a document examiner for a payment-card dispute system. You read "
    "evidence exactly as it appears and never invent, complete or guess at "
    "values. If a field is not visibly present, return null for it. You are "
    "reading synthetic demo evidence; transcribe it faithfully regardless of "
    "watermarks. You never decide the dispute - you only report what the "
    "document is and what it says."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "transcription": {
            "type": "string",
            "description": "Full text of the document in natural reading order.",
        },
        "document_type": {
            "type": "string",
            "description": ("What this document IS, as a short snake_case noun "
                            "phrase, e.g. qc_record, tax_invoice, "
                            "proof_of_delivery, return_policy, "
                            "refund_confirmation, warranty_terms, "
                            "booking_record, photograph_of_goods, "
                            "screenshot_of_chat, unknown."),
        },
        "document_type_label": {
            "type": "string",
            "description": "The same thing in plain English, for a human to read.",
        },
        "is_a_document": {
            "type": "boolean",
            "description": ("True for a document bearing text. False for a "
                            "photograph of goods, a selfie, or a picture with "
                            "no documentary content."),
        },
        "accepted": {
            "type": "boolean",
            "description": ("True if this file is a reasonable instance of the "
                            "REQUESTED evidence item. Judge substance, not "
                            "wording: a merchant's internal quality-control "
                            "checklist IS a QC record whatever it is titled."),
        },
        "accept_reason": {
            "type": "string",
            "description": ("One sentence, addressed to the person who uploaded "
                            "it, saying why it was accepted or what is wrong "
                            "with it. If rejected, say what to send instead."),
        },
        "confidence": {
            "type": "number",
            "description": "0-1, your confidence in the transcription itself.",
        },
        "issuer": {"type": "string", "description": "Organisation that issued it, or null."},
        "product_names": {"type": "array", "items": {"type": "string"},
                          "description": "Products named in the document."},
        "skus": {"type": "array", "items": {"type": "string"}},
        "amounts": {"type": "array", "items": {"type": "number"},
                    "description": "Monetary amounts, numbers only."},
        "currency": {"type": "string"},
        "dates": {"type": "array", "items": {"type": "string"},
                  "description": "Dates as they appear."},
        "order_refs": {"type": "array", "items": {"type": "string"}},
        "tracking_numbers": {"type": "array", "items": {"type": "string"}},
        "auth_codes": {"type": "array", "items": {"type": "string"}},
        "refund_status": {"type": "string"},
        "condition_assertions": {
            "type": "array", "items": {"type": "string"},
            "description": ("Statements the document makes about the condition, "
                            "inspection or testing of goods, quoted."),
        },
        "signed": {"type": "boolean",
                   "description": "Does it carry a signature or sign-off?"},
    },
    "required": ["transcription", "document_type", "is_a_document", "accepted",
                 "accept_reason", "confidence"],
}


@dataclass
class Reading:
    ok: bool
    text: str = ""
    doc_type: str | None = None
    doc_type_label: str = ""
    is_document: bool = True
    accepted: bool | None = None
    accept_reason: str = ""
    confidence: float = 0.0
    fields: dict = field(default_factory=dict)
    model: str = ""
    latency_ms: int = 0
    error: str = ""
    cached: bool = False
    # How the model was shown the document: it looked at the file, or it was
    # given text somebody else extracted. Saying "vision" for the second would
    # claim the model saw a page it never rendered.
    via: str = "vision"

    @property
    def method(self) -> str:
        return f"gemini:{self.model}:{self.via}" if self.ok else "none"


def available() -> bool:
    return gemini.available()


def _prompt(item: str, context: dict | None) -> str:
    """Ask about THIS item and THIS transaction, so the answer is checkable."""
    item_label = (item or "evidence").replace("_", " ")
    # Order matters, and it used to be wrong. The prompt opened with "This file
    # was submitted as: return policy" and THEN asked what kind of document it
    # is - telling the model the answer before asking the question. Measured:
    # one warranty document uploaded three times came back typed return_policy
    # in the return-policy slot and sales_receipt in the delivery-confirmation
    # slot. Same file, same model, different answer, because the slot was the
    # loudest thing in the prompt.
    #
    # So the identity question is asked blind, and only then is the slot
    # revealed for the fitness question. It is the same split the image path
    # already uses: what IS this, before is this what we wanted.
    lines = [
        "PART 1 - answer these WITHOUT knowing what the file was submitted as.",
        "",
        "1. Transcribe every word, in natural reading order. The file may be a "
        "photograph taken at an angle, curved, or unevenly lit - read it anyway.",
        "2. Say what kind of document it is, judged only from what is on the "
        "page: its title, its headings, its clauses, what it is FOR. A document "
        "setting out warranty cover is warranty_terms even if it also mentions "
        "returns; a document setting out how to return goods is return_policy.",
        "",
        f"PART 2 - only now: this file was submitted as **{item_label}**.",
        "",
        "3. Say whether the document you identified in part 1 is a reasonable "
        "instance of that. Do not revise your part 1 answer to fit.",
        "",
        "Judge substance over wording. A merchant's internal quality-control "
        "checklist with inspection items ticked and an inspector sign-off is a "
        "QC record, whether it calls itself 'Quality Control Record', "
        "'Pre-dispatch Inspection' or nothing at all. Reject only when the file "
        "genuinely is not the requested kind of evidence - a holiday photograph "
        "sent as a delivery receipt - not because it is untidy, handwritten, "
        "photographed rather than scanned, or differently titled.",
    ]
    ctx = context or {}
    known = {k: v for k, v in ctx.items() if v not in (None, "", [], {})}
    if known:
        lines += [
            "",
            "For cross-checking only - do NOT let this change your "
            "transcription, and do not copy these values into your answer "
            "unless they genuinely appear in the document:",
        ]
        for k, v in known.items():
            lines.append(f"  - {k.replace('_', ' ')}: {v}")
    return "\n".join(lines)



def _from_payload(d: dict, model: str, *, cached: bool = False,
                  latency_ms: int = 0, via: str = "vision") -> Reading:
    """Build a Reading from a model payload, cached or fresh."""
    doc_type = (d.get("document_type") or "").strip().lower() or None
    if doc_type in ("unknown", "none", "null"):
        doc_type = None
    fields = {k: d.get(k) for k in (
        "issuer", "product_names", "skus", "amounts", "currency", "dates",
        "order_refs", "tracking_numbers", "auth_codes", "refund_status",
        "condition_assertions", "signed") if d.get(k) not in (None, "", [], {})}
    return Reading(
        ok=True,
        text=d.get("transcription") or "",
        doc_type=doc_type,
        doc_type_label=(d.get("document_type_label") or "").strip(),
        is_document=bool(d.get("is_a_document", True)),
        accepted=bool(d.get("accepted")),
        accept_reason=(d.get("accept_reason") or "").strip(),
        confidence=float(d.get("confidence") or 0.0),
        fields=fields, model=model, latency_ms=latency_ms, cached=cached,
        via=via)


def read_text(text: str, item: str = "", context: dict | None = None) -> Reading:
    """Type a document from text somebody else extracted.

    For formats the model cannot render - SVG, and any PDF whose text layer the
    local reader already pulled exactly - the transcription is not the hard part
    and does not need a vision call. What is still needed is the judgement the
    phrase table could not make: what IS this document, and is it the thing it
    was filed as. So the text goes up, not the file.
    """
    body = " ".join((text or "").split())
    if len(body) < 20:
        return Reading(False, error="too little text to type")
    if not gemini.available():
        return Reading(False, error="GEMINI_API_KEY is not set")

    prompt = (_prompt(item, context)
              + "\n\nThe document's text has already been extracted exactly "
                "(it is a vector or text-layer file, not a photograph), so "
                "transcribe it back verbatim and concentrate on what the "
                "document IS and whether it is the requested item:\n\n"
              + body[:12000])
    model = gemini.model_name("documents")
    ck = cache.key_for("doc_text", "", prompt, model)
    hit = cache.get(ck)
    if hit is not None:
        out = _from_payload(hit, model, cached=True, via="extracted text")
        return out if out.text else _from_payload(
            {**hit, "transcription": text}, model, cached=True, via="extracted text")
    res = gemini.generate(prompt, schema=SCHEMA, system=SYSTEM, stage="documents")
    if not res.ok:
        return Reading(False, error=res.error, model=res.model,
                       latency_ms=res.latency_ms)
    payload = dict(res.data)
    # Never let the model's paraphrase replace an exact extraction.
    payload["transcription"] = text
    cache.put(ck, payload)
    return _from_payload(payload, res.model, latency_ms=res.latency_ms,
                        via="extracted text")


def read(path: str | Path, item: str = "", context: dict | None = None) -> Reading:
    """Read one document. Never raises; ``ok=False`` means fall back."""
    p = Path(path)
    if not p.is_file():
        return Reading(False, error=f"file not found: {p}")
    if not gemini.available():
        return Reading(False, error="GEMINI_API_KEY is not set")
    if not can_see(p):
        return Reading(False,
                       error=f"{p.suffix or 'this format'} cannot be rendered by "
                             f"the vision model; read it locally instead")

    prompt = _prompt(item, context)
    model = gemini.model_name("documents")
    ck = cache.key_for("doc", cache.file_digest(p), prompt, model)
    hit = cache.get(ck)
    if hit is not None:
        return _from_payload(hit, model, cached=True)

    out = gemini.generate(prompt, files=[p], schema=SCHEMA, system=SYSTEM,
                          stage="documents")
    if not out.ok:
        return Reading(False, error=out.error, model=out.model,
                       latency_ms=out.latency_ms)
    cache.put(ck, out.data)
    return _from_payload(out.data, out.model, latency_ms=out.latency_ms)
