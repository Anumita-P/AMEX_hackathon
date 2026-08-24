"""Layer 4: Evidence scoring.

Every evidence item is scored INDEPENDENTLY on three auditable axes:
  relevance   - how central the item is to this dispute type (from rules)
  reliability - source trustworthiness x verification status
  strength    - combined signal used by the decision engine

Deterministic anchors (from the technical design):
  signed delivery confirmation -> 0.90 STRONG
  merchant email               -> 0.60 MODERATE
  customer screenshot          -> 0.35 WEAK
  verified image evidence      -> similarity-driven (e.g. 0.82 STRONG)
"""
from __future__ import annotations

# Base reliability by evidence item type (deterministic, auditable).
# A written statement that answers nothing cannot read as MODERATE evidence.
# Sits below the WEAK/MODERATE boundary (0.50) with room to spare, so a refusal
# or an off-topic account is unambiguous to anyone reading the case.
NIL_STATEMENT_CEILING = 0.22

BASE_RELIABILITY = {
    "signature_proof": 0.90,
    "delivery_scan": 0.85,
    "gps_metadata": 0.80,
    "transaction_records": 0.85,
    "authorization_records": 0.85,
    "transaction_location": 0.80,
    "device_fingerprint": 0.80,
    "authentication_status": 0.85,
    "spending_history": 0.70,
    "original_transaction": 0.85,
    "settlement_status": 0.80,
    "refund_reference": 0.75,
    "order_records": 0.80,
    "sku_record": 0.85,
    "checkin_record": 0.80,
    "booking_record": 0.75,
    "cancellation_record": 0.70,
    "shipping_record": 0.75,
    "merchant_packaging_qc": 0.68,
    "merchant_qc_record": 0.68,
    "merchant_refund_confirmation": 0.72,
    "merchant_catalogue": 0.65,
    "return_policy": 0.65,
    "communication_history": 0.55,
    "merchant_response": 0.60,
    "customer_statement": 0.40,
    "customer_photo": 0.45,
    "customer_damage_photo": 0.45,
    "packaging_label": 0.55,
    "delivery_photo": 0.60,
    "timestamp_analysis": 0.75,
    "screenshot": 0.35,
    "merchant_email": 0.60,
}


def expected_strength(item: str) -> float:
    """What a sound example of this document normally scores.

    Used to turn a raw strength into "did this arrive at the quality its type
    implies?" - a QC record at 0.68 is a full-quality QC record; the same item at
    0.10 is a rejected one. Without a reference point a coverage ratio built from
    strengths would under-credit every good document, because no base reliability
    reaches 1.0.
    """
    return BASE_RELIABILITY.get(item, 0.55)


def quality(ev: dict | None) -> float:
    """0..1 - how close this item is to a sound example of its own type."""
    if not ev:
        return 0.0
    base = expected_strength(ev.get("item", ""))
    if base <= 0:
        return 0.0
    return max(0.0, min(1.0, float(ev.get("strength", 0.0)) / base))


def band_for(strength: float) -> str:
    if strength >= 0.75:
        return "STRONG"
    if strength >= 0.50:
        return "MODERATE"
    return "WEAK"


# What the vision model's severity words are worth, on the same 0-1 scale the
# trained head reports. Kept here rather than in the vision engine because it
# is a scoring judgement: how much a word like "moderate" should move money.
VLM_SEVERITY = {"none": 0.0, "minor": 0.30, "moderate": 0.66, "severe": 0.90}

# Two readers disagreeing about whether goods are damaged is information, and
# what it says is "do not be confident". The damage term is shrunk rather than
# resolved in either reader's favour, which pulls the item away from the
# auto-decide thresholds and toward a human.
DISAGREEMENT_SHRINK = 0.60

# How much a document's read-confidence discounts it.
#
# The reader reports how well it could actually make out the file. That number
# was computed, shown in the interface, and then never consulted: a QC record
# read cleanly at 0.98 and a smeared one read at 0.56 scored identically, so
# the score claimed a certainty the reading did not have.
#
# A poor read is discounted, never promoted: a clean read earns the item's
# ordinary reliability and no more. The floor is 0.65 rather than 0 because a
# document that was hard to read still exists and was still filed - the
# uncertainty is about what it says, not about whether it is there.
DOC_CONFIDENCE_CLEAN = 0.90     # at or above this, no discount
DOC_CONFIDENCE_POOR = 0.50      # at or below this, the full discount
DOC_CONFIDENCE_FLOOR = 0.65     # smallest multiplier applied


def document_confidence_factor(confidence) -> float:
    """Multiplier in [DOC_CONFIDENCE_FLOOR, 1.0] for how well a file was read."""
    try:
        conf = float(confidence)
    except (TypeError, ValueError):
        return 1.0
    if conf >= DOC_CONFIDENCE_CLEAN:
        return 1.0
    if conf <= DOC_CONFIDENCE_POOR:
        return DOC_CONFIDENCE_FLOOR
    span = DOC_CONFIDENCE_CLEAN - DOC_CONFIDENCE_POOR
    frac = (conf - DOC_CONFIDENCE_POOR) / span
    return round(DOC_CONFIDENCE_FLOOR + (1.0 - DOC_CONFIDENCE_FLOOR) * frac, 4)


def _vlm_damage_signal(ai: dict) -> tuple[float, float] | None:
    """The vision model's own (severity, confidence), or None if it has none.

    Ignored where the relevance gate ruled the photograph cannot show condition
    at all: a confident reading of a barcode is still a reading of a barcode.
    """
    vlm = ai.get("vlm") or {}
    stage_b = vlm.get("stage_b") or {}
    if not stage_b or not stage_b.get("usable_as_condition_evidence"):
        return None
    damaged = stage_b.get("damaged")
    if isinstance(damaged, str):
        damaged = {"yes": True, "no": False}.get(damaged.lower())
    if damaged is None:
        return None
    sev = VLM_SEVERITY.get(str(stage_b.get("severity") or "").lower())
    if sev is None:
        sev = 0.50 if damaged else 0.0
    try:
        conf = float(vlm.get("confidence") or 0.60)
    except (TypeError, ValueError):
        conf = 0.60
    return sev, max(0.0, min(1.0, conf))


def strength_for_image(ai: dict | None, claim: str = "damage") -> float:
    """Image evidence strength derived from vision outputs.

    claim='damage'  : match + damage severity support the card member.
    claim='mismatch': visual/SKU MISMATCH is the supporting signal.
    """
    if not ai:
        return 0.40
    ver = ai.get("verification") or {}
    dmg = ai.get("damage") or {}
    sim = float(ver.get("similarity", 0.5))
    if claim == "mismatch":
        inv = 1.0 - sim
        label_clarity = float(dmg.get("confidence", 0.5)) if not dmg.get("product_consistent", True) else 0.6
        return round(min(0.95, 0.18 + 0.40 * inv + 0.35 * label_clarity), 2)
    sev_score = float(dmg.get("severity_score", 0.0))
    conf = float(dmg.get("confidence", 0.5))
    if dmg.get("damaged") is None:
        return round(max(0.25, 0.18 + 0.25 * sim), 2)
    if not dmg.get("damaged"):
        return round(max(0.2, 0.18 + 0.25 * sim), 2)
    # Both readers answer the same question with different strengths, so both
    # are heard. The head reports a measured frequency over 9,959 labelled
    # photographs; the vision model reports a judgement and can read a model
    # number off a box. Averaging is not a claim that they are equally right -
    # it is a refusal to discard one of two independent readings.
    damage_term = sev_score * conf
    vlm_signal = _vlm_damage_signal(ai)
    if vlm_signal:
        v_sev, v_conf = vlm_signal
        damage_term = (damage_term + v_sev * v_conf) / 2.0
    if ai.get("disagreement"):
        damage_term *= DISAGREEMENT_SHRINK
    return round(min(0.95, 0.18 + 0.40 * sim + 0.35 * damage_term), 2)


def score_item(ev: dict, corroborating: int = 0) -> dict:
    """Score one evidence item. `ev` needs: item, source, verified, kind;
    optionally ai (vision outputs) and claim context."""
    item = ev.get("item", "")
    kind = ev.get("kind", "structured")
    verified = bool(ev.get("verified"))

    # Route on WHAT WAS DONE to the item, not on how it was filed. Curated
    # evidence arrives as kind="image"; anything uploaded through a portal is
    # stored as kind="upload" whatever it is. So a card member's damage
    # photograph - gated as condition evidence, verified as the transacted
    # product, and read by the damage head as severe at 0.998 confidence - was
    # scored at the flat base reliability for its item type (0.45, WEAK) and
    # every one of those model outputs was discarded. If vision produced a
    # reading, the reading is the evidence.
    if ev.get("ai") and ("damage" in ev["ai"] or "verification" in ev["ai"]):
        base = strength_for_image(ev["ai"], ev.get("claim", "damage"))
    else:
        base = BASE_RELIABILITY.get(item, 0.55)
        # A document whose contents agree with the transaction record is worth
        # more than one that merely exists; one that contradicts it is worth
        # less. Bounded so that reading a document corroborates rather than
        # overrides the source-based prior.
        # The document analysis lives in two places: `doc`, set by the pipeline
        # during the run, and `ai["document"]`, persisted on the row. Reading
        # only the first meant `actions.recalculate` - the path a merchant
        # response takes on an already-assessed case - scored every document on
        # its item name alone. A passport photograph correctly flagged
        # "not_a_document" during the pipeline went back to 0.65 the moment the
        # merchant submitted their statement, because the verdict was on the row
        # and nothing read it.
        doc = ev.get("doc") or ((ev.get("ai") or {}).get("document")) or {}
        if doc.get("misfiled") or doc.get("contradicted"):
            # The file is not the kind of document it was filed as. It cannot
            # answer the requirement it was submitted against, so it must not
            # carry that requirement's reliability - a photograph dropped into
            # the return-policy slot scored 0.65, the same as a real policy,
            # because the score came from the item name and nothing else.
            base = 0.10
        elif doc.get("available"):
            base = max(0.05, min(0.95, base + float(doc.get("adjustment", 0.0))))
            # How well the file could actually be read now moves the number.
            if doc.get("extraction_confidence") is not None:
                base = max(0.05, round(
                    base * document_confidence_factor(doc["extraction_confidence"]), 4))
        if item == "customer_statement" and ev.get("source") == "card_member":
            base = 0.40
        # A written account is the one piece of evidence that is nothing but
        # language, and it was the one piece scored purely on its item name -
        # every merchant response 0.74 and every card member statement 0.54,
        # whatever they said. Where the statement has been read, what it
        # actually contains moves it: a refusal to engage or an admission drags
        # it down, a specific account with dates and references lifts it.
        # Bounded, because a statement is still a statement.
        st = (ev.get("ai") or {}).get("statement") or {}
        if st.get("read") and st.get("multiplier"):
            base = max(0.05, min(0.95, base * float(st["multiplier"])))
        # verification bonus (authoritative records >= 0.85 are already max-grade)
        if verified and base < 0.85 and not (doc.get("misfiled") or doc.get("contradicted")):
            base = min(0.95, base + 0.05)

    # corroboration: independent items pointing the same way add confidence
    base = min(0.95, base + 0.03 * min(3, corroborating))

    # A statement that refuses to engage, or that is not about this dispute at
    # all, is capped at WEAK - it cannot be lifted back over the line by the
    # bonuses that reward substantive evidence.
    #
    # Multiplying alone was not enough. "I wont provide any evidence" scaled
    # 0.60 -> 0.39, then collected +0.05 for being a verified record and +0.09
    # for corroboration, landing at 0.53 and reading MODERATE. Those bonuses
    # exist to reward evidence that says something; a refusal earns neither.
    st_read = (ev.get("ai") or {}).get("statement") or {}
    if st_read.get("read") and (st_read.get("refuses_to_engage")
                                or st_read.get("addresses_the_dispute") is False):
        base = min(base, NIL_STATEMENT_CEILING)

    relevance = 1.0 if ev.get("critical") else 0.75
    strength = round(base, 2)
    return {
        "relevance": round(relevance, 2),
        "reliability": round(base, 2),
        "strength": strength,
        "band": band_for(strength),
        "verified": verified,
    }


def score_all(evidence_rows: list[dict]) -> list[dict]:
    """Score every item independently. Deterministic and auditable."""
    n = len(evidence_rows)
    out = []
    for ev in evidence_rows:
        corroborating = max(0, min(3, n - 1)) if ev.get("verified") else 0
        scores = score_item(ev, corroborating=corroborating)
        out.append({**ev, **scores})
    return out
