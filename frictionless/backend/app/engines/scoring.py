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


def band_for(strength: float) -> str:
    if strength >= 0.75:
        return "STRONG"
    if strength >= 0.50:
        return "MODERATE"
    return "WEAK"


# Uplift applied to image-evidence strength when the Stage B assessment came
# from a model GROUNDED in real damage imagery rather than a zero-shot or
# precomputed one. A grounded "severe crack" is backed by thousands of real
# labelled photographs; an ungrounded one is a generic prior. That difference
# is worth something, but deliberately not much - the model still only raises
# one evidence item's strength, and the rule engine still decides.
GROUNDED_STRENGTH_UPLIFT = 0.05
GROUNDED_STRENGTH_CAP = 0.75


def grounding_mode(ai: dict | None) -> str:
    """GROUNDED_* / ZERO_SHOT / DEMO for this image's Stage B assessment."""
    dmg = (ai or {}).get("damage") or {}
    return str((dmg.get("provenance") or {}).get("mode", "")).upper()


def is_grounded(ai: dict | None) -> bool:
    return grounding_mode(ai).startswith("GROUNDED")


def strength_for_image(ai: dict | None, claim: str = "damage") -> float:
    """Image evidence strength derived from vision outputs.

    claim='damage'  : match + damage severity support the card member.
    claim='mismatch': visual/SKU MISMATCH is the supporting signal.

    A grounded Stage B assessment earns a small uplift (see
    GROUNDED_STRENGTH_UPLIFT); an ungrounded one is scored exactly as before,
    so nothing about existing behaviour changes until grounding is real.
    """
    if not ai:
        return 0.40
    base = _strength_for_image_raw(ai, claim)
    if is_grounded(ai):
        base = min(GROUNDED_STRENGTH_CAP, round(base + GROUNDED_STRENGTH_UPLIFT, 2)) \
            if base < GROUNDED_STRENGTH_CAP else base
    return base


def _strength_for_image_raw(ai: dict, claim: str) -> float:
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
    return round(min(0.95, 0.18 + 0.40 * sim + 0.35 * sev_score * conf), 2)


def score_item(ev: dict, corroborating: int = 0) -> dict:
    """Score one evidence item. `ev` needs: item, source, verified, kind;
    optionally ai (vision outputs) and claim context."""
    item = ev.get("item", "")
    kind = ev.get("kind", "structured")
    verified = bool(ev.get("verified"))

    if kind == "image" and ev.get("ai"):
        base = strength_for_image(ev["ai"], ev.get("claim", "damage"))
    else:
        base = BASE_RELIABILITY.get(item, 0.55)
        if item == "customer_statement" and ev.get("source") == "card_member":
            base = 0.40
        # verification bonus (authoritative records >= 0.85 are already max-grade)
        if verified and base < 0.85:
            base = min(0.95, base + 0.05)

    # corroboration: independent items pointing the same way add confidence
    base = min(0.95, base + 0.03 * min(3, corroborating))

    relevance = 1.0 if ev.get("critical") else 0.75
    strength = round(base, 2)
    out = {
        "relevance": round(relevance, 2),
        "reliability": round(base, 2),
        "strength": strength,
        "band": band_for(strength),
        "verified": verified,
    }
    # Carry the Stage B provenance onto the scored row so the evidence viewer
    # can label WHY an image scored what it did, rather than asserting it.
    if kind == "image" and ev.get("ai"):
        mode = grounding_mode(ev["ai"])
        if mode:
            out["grounding_mode"] = mode
            out["grounded"] = mode.startswith("GROUNDED")
    return out


def score_all(evidence_rows: list[dict]) -> list[dict]:
    """Score every item independently. Deterministic and auditable."""
    n = len(evidence_rows)
    out = []
    for ev in evidence_rows:
        corroborating = max(0, min(3, n - 1)) if ev.get("verified") else 0
        scores = score_item(ev, corroborating=corroborating)
        out.append({**ev, **scores})
    return out
