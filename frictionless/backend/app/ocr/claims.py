"""Read what a document SAYS, not just the identifiers printed on it.

The problem this exists for
---------------------------
Everything else in the document layer extracts identifiers - amounts, SKUs,
tracking numbers, dates - and compares them to the transaction record. That
catches a forged total. It is blind to the sentence that actually decides a
dispute.

Two proof-of-delivery slips, both read at 0.96 OCR confidence:

    a2:  "Received By: R. SHARMA (signed in person). Parcel condition at
          handover: carton sealed, tamper tape intact, no external damage."
    b2:  "Received By: Left at door - unattended, no signature obtained.
          Parcel condition at handover: carton corner crushed on arrival."

One says the customer took delivery of an undamaged parcel in person. The other
says nobody checked and the box arrived crushed. They scored **identically**,
because the score came from the item type and nothing read the words.

How it works
------------
Zero-shot natural language inference, using the same DeBERTa checkpoint the
dispute classifier already runs - so this adds no dependency, no API key, no
network call, and nothing that can fail closed in `AI_MODE=strict`.

Each evidence item carries a small set of CLAIMS phrased as statements. The
model is asked, sentence by sentence, whether the document entails each one. The
sentence that scores highest is returned with the score, so every finding points
at the words it came from - the same discipline the rest of the system uses: a
contradiction must be traceable to located text, never to a model's say-so.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# Only a confident entailment counts. Below this the document is treated as
# silent on the point, which is the honest reading of a sentence the model is
# unsure about - and silence is already handled everywhere downstream.
ENTAILED = 0.75
CONTRADICTED = 0.75

# item -> claims. `key` is what the decision engine asks for; `hypothesis` is the
# sentence the model tests against the document.
CLAIMS: dict[str, list[dict]] = {
    "delivery_confirmation": [
        {"key": "signed_for",
         "hypothesis": "The parcel was signed for in person by the recipient."},
        {"key": "left_unattended",
         "hypothesis": "The parcel was left unattended without a signature."},
        {"key": "damage_noted_on_arrival",
         "hypothesis": "The packaging was damaged, crushed or dented on arrival."},
        {"key": "condition_checked",
         "hypothesis": "The parcel was recorded as sealed and undamaged at handover."},
    ],
    "merchant_packaging_qc": [
        {"key": "item_inspected_undamaged",
         "hypothesis": "The item was inspected before dispatch and found undamaged."},
        {"key": "protective_packaging",
         "hypothesis": "The item was packed with foam, corner protectors or a "
                       "double-wall carton."},
        {"key": "packaging_inadequate",
         "hypothesis": "The packaging was a single-wall carton with no foam and no "
                       "corner protection."},
        {"key": "fragile_marked",
         "hypothesis": "The parcel was marked fragile."},
    ],
    "merchant_qc_record": [
        {"key": "item_inspected_undamaged",
         "hypothesis": "The item was inspected before dispatch and found undamaged."},
        {"key": "protective_packaging",
         "hypothesis": "The item was packed with protective material."},
    ],
    "transaction_records": [
        {"key": "duplicate_charge",
         "hypothesis": "The same order was charged twice."},
        {"key": "single_order_reference",
         "hypothesis": "Only one order was placed by this customer."},
        {"key": "reversal_issued",
         "hypothesis": "A reversal or refund was issued for the second charge."},
        {"key": "charges_are_distinct",
         "hypothesis": "The two charges are for different orders or different amounts."},
    ],
    "order_records": [
        {"key": "single_order_reference",
         "hypothesis": "Only one order was placed by this customer."},
        {"key": "duplicate_charge",
         "hypothesis": "The same order was charged twice."},
    ],
    "authorization_records": [
        {"key": "two_authorisations_one_order",
         "hypothesis": "Two authorisations were taken against a single order."},
        {"key": "reversal_issued",
         "hypothesis": "A reversal or refund was issued."},
    ],
    "merchant_refund_confirmation": [
        {"key": "refund_issued",
         "hypothesis": "A refund was issued to the customer."},
        {"key": "refund_not_settled",
         "hypothesis": "The refund was initiated but settlement is still pending."},
    ],
    "return_policy": [
        {"key": "covers_transit_damage",
         "hypothesis": "Items damaged in transit may be returned for a refund."},
        {"key": "refund_to_original_method",
         "hypothesis": "Refunds are issued to the original payment method."},
        {"key": "excludes_damage",
         "hypothesis": "Damaged or opened items are not eligible for return."},
    ],
}

# Split on full stops, semicolons and line breaks - NEVER on a colon. A colon
# separates a label from its value ("Damage reported at doorstep: NONE"), and
# splitting there handed the model the label alone: it read "Damage reported at
# doorstep:" and entailed that damage HAD been reported, at 0.915, on a delivery
# note that says the opposite.
_SENTENCE = re.compile(r"(?<=[.;])\s+|\n+")


@dataclass
class Claim:
    key: str
    hypothesis: str
    score: float
    entailed: bool
    source: str = ""            # the sentence the score came from


@dataclass
class Reading:
    item: str
    claims: list = field(default_factory=list)
    model: str = ""
    sentences: int = 0

    def get(self, key: str) -> Claim | None:
        return next((c for c in self.claims if c.key == key), None)

    def says(self, key: str) -> bool:
        c = self.get(key)
        return bool(c and c.entailed)

    def public(self) -> dict:
        return {"item": self.item, "model": self.model, "sentences": self.sentences,
                "claims": [{"key": c.key, "hypothesis": c.hypothesis,
                            "score": round(c.score, 3), "entailed": c.entailed,
                            "source": c.source} for c in self.claims]}


def _sentences(text: str) -> list[str]:
    """Split into candidate sentences, keeping fragments long enough to mean
    something. OCR output has no reliable punctuation, so this is deliberately
    loose - a fragment that carries the finding is still the provenance."""
    parts = [" ".join(p.split()) for p in _SENTENCE.split(text or "")]
    return [p for p in parts if len(p) >= 18][:40]


def read(item: str, text: str) -> Reading | None:
    """Test this item's claims against the document text.

    Returns None when there is nothing to ask (no claims for the item) or the
    classifier is unavailable - callers treat that exactly as they treat a
    document that says nothing.
    """
    specs = CLAIMS.get(item)
    if not specs or not (text or "").strip():
        return None
    sentences = _sentences(text)
    if not sentences:
        return None
    try:
        from ..models.classification.factory import get_classifier
        clf = get_classifier()
        pipe = getattr(clf, "_pipe", None)
        if pipe is None:
            return None
    except Exception:
        return None

    hypotheses = [s["hypothesis"] for s in specs]
    best: dict[str, tuple[float, str]] = {h: (0.0, "") for h in hypotheses}

    # Test single fragments AND overlapping windows of consecutive ones.
    #
    # OCR line breaks fall wherever the layout put them, not where the sentence
    # ends. A genuine policy clause came back split across two lines -
    #     "1.Itemsthatarrivedamagedmaybereturnedwithin7daysofdelivery"
    #     "forafullrefund,includingoriginalshippingcharges."
    # - and the first half alone scored 0.522 for "may be returned for a refund",
    # because the half that says "for a refund" was in the other fragment.
    # Rejoined, the same model scores it 0.997. A claim that straddles a line
    # break is still made by the document.
    candidates = list(sentences)
    for n in (2, 3):
        candidates += [" ".join(sentences[i:i + n])
                       for i in range(len(sentences) - n + 1)]
    try:
        for sent in candidates:
            out = pipe(sent, candidate_labels=hypotheses, multi_label=True)
            for label, score in zip(out["labels"], out["scores"]):
                if score > best[label][0]:
                    best[label] = (float(score), sent)
    except Exception:
        return None

    reading = Reading(item=item, sentences=len(candidates),
                      model=getattr(clf, "name", "zero-shot NLI"))
    for spec in specs:
        score, source = best[spec["hypothesis"]]
        reading.claims.append(Claim(
            key=spec["key"], hypothesis=spec["hypothesis"], score=score,
            entailed=score >= ENTAILED, source=source if score >= ENTAILED else ""))
    return reading
