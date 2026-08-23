"""Layer 6: Fair-weighted decision engine.

Category-specific weights applied to pre-scored evidence signals.
Score scale: -1.0 (favours merchant) .. +1.0 (favours card member).
Thresholds are CONFIGURABLE in configuration/decision.yaml.

Separation of concerns:
  * ML produced the understanding (classification, vision outputs).
  * THIS module decides, deterministically, from structured facts.
  * Integrity is advisory and can only escalate, never deny.
"""
from __future__ import annotations

from .. import config


# --------------------------------------------------------------------------
# helpers over the evidence bundle
# --------------------------------------------------------------------------
def _by_item(bundle: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for ev in bundle:
        out.setdefault(ev["item"], []).append(ev)
    return out


def _best(items: list[dict]) -> dict | None:
    return max(items, key=lambda e: e.get("strength", 0.0)) if items else None


def _clip(x: float) -> float:
    return max(-1.0, min(1.0, x))


def _ai_flag(ev: dict | None, path: str):
    cur = (ev or {}).get("ai") or {}
    for p in path.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(p)
    return cur


# --------------------------------------------------------------------------
# dimension signal functions -> each returns [-1, +1]
# +1 favours the card member, -1 favours the merchant.
# --------------------------------------------------------------------------
def _qd_product_condition(items: dict, ctx: dict) -> tuple[float, str]:
    photo = _best(items.get("customer_damage_photo", []) + items.get("customer_photo", []))

    # ---- wrong-item claims are settled by records, not by similarity -------
    # Stage A establishes product CATEGORY only (see clip_model.verify_product);
    # a different model of the same kind of product scores as similar to the
    # listing as the genuine article does. Identity therefore comes from the SKU
    # record, which is an exact comparison and auditable.
    if ctx.get("claim") == "mismatch":
        sku = _best(items.get("sku_record", []))
        data = (sku.get("data") if sku else None) or {}
        ordered, shipped = data.get("ordered_sku"), data.get("shipped_sku")
        pair = f" (ordered {ordered}, shipped {shipped})" if ordered and shipped else ""
        if data.get("mismatch"):
            return 0.85, f"wrong item confirmed by SKU record{pair}"
        if sku is not None and data.get("mismatch") is False:
            return -0.30, f"SKU record shows the ordered item was shipped{pair}"
        instance = _ai_flag(photo, "verification.instance_verified")
        if photo is not None and instance is None:
            return 0.25, ("wrong-item claim cannot be settled from the photograph alone - "
                          "image analysis establishes product category, not model identity; "
                          "SKU or serial evidence required")
        return 0.10, "no SKU record and no usable image evidence for a wrong-item claim"

    # ---- damage claims ------------------------------------------------------
    if not photo or not photo.get("ai"):
        return -0.10, "no analysed product evidence"
    # Three states, not two. Stage A abstains when the purchase has no reference
    # photograph, because the only description available is then whatever the
    # customer typed at filing, and a catalogue name moves the similarity by more
    # than the margin that separates a right product from a wrong one. Treating
    # "cannot tell" as "not consistent" charged the card member for the system's
    # own missing reference data.
    category_ok = _ai_flag(photo, "verification.category_consistent")
    damaged = _ai_flag(photo, "damage.damaged")
    strength = photo.get("strength", 0.4)
    if category_ok is False:
        return 0.10, "photograph is not consistent with the transacted product category"
    if category_ok is None:
        if damaged:
            dmg_conf = _ai_flag(photo, "damage.confidence") or 0.5
            return _clip(0.20 + 0.35 * strength * (0.5 + 0.5 * dmg_conf)), \
                ("damage confirmed in the photograph, but no reference image exists "
                 "for this purchase, so it cannot be tied to the transacted product")
        return 0.15, ("no reference image for this purchase - the photograph can be "
                      "neither confirmed nor ruled out as the transacted product")
    if damaged is None:
        return 0.33, "image verified but damage assessment is inconclusive"
    if damaged:
        dmg_conf = _ai_flag(photo, "damage.confidence") or 0.5
        return _clip(0.40 + 0.50 * strength * (0.5 + 0.5 * dmg_conf)), \
            "image verified as disputed product with confirmed damage"
    return -0.35, "image verified but no damage detected"


def _qd_merchant_docs(items: dict, required_merchant: list[str]) -> tuple[float, str]:
    """Has the merchant discharged the burden this dispute puts on them?

    The sign here used to run backwards. It computed
    ``-0.80 + 0.70 * ratio``, so a merchant who produced NOTHING scored -0.80 -
    strongly in their own favour - and producing everything moved the score
    towards the card member. That contradicts two things the system already
    says out loud:

      * burden.py, for this very category: "Merchant - show the item was
        undamaged at the time of shipment. If not met: outcome leans toward the
        card member." The explanation shown to the customer said one thing while
        the arithmetic underneath it did the opposite.
      * _nr_delivery_proof, the sibling function for the identical burden
        structure, returns +0.9 with the note "merchant provided no delivery
        evidence - burden of proof not discharged".

    So the mapping now matches the stated burden: nothing produced leans toward
    the card member, a complete answer leans toward the merchant.
    """
    provided = [i for i in required_merchant if items.get(i)]
    ratio = len(provided) / len(required_merchant) if required_merchant else 1.0

    contradict = any((_ai_flag(_best(items.get(i, [])), "damage.product_consistent") is False)
                     for i in provided)
    # merchant's own structured records proving a mismatch/contradiction
    records_contradict = any(((items.get(i, [{}])[0].get("data") or {}).get("mismatch"))
                             for i in provided if items.get(i))
    if contradict or records_contradict:
        # Evidence the merchant produced that undercuts their own position is
        # the strongest thing in this dimension, whatever the coverage ratio.
        return 0.85, "merchant's own records contradict the merchant position"

    # ratio 0.0 -> +0.80  burden not discharged, leans to the card member
    # ratio 1.0 -> -0.70  burden discharged, leans to the merchant
    s = 0.80 - 1.50 * ratio
    if not required_merchant:
        note = "no merchant documentation required for this dispute type"
    elif not provided:
        note = (f"merchant provided none of the {len(required_merchant)} required "
                f"document(s) - burden of proof not discharged")
    else:
        note = (f"merchant documentation {len(provided)}/{len(required_merchant)} "
                f"provided")
    return _clip(s), note


def _qd_delivery(items: dict) -> tuple[float, str]:
    dc = _best(items.get("delivery_confirmation", []))
    if dc and dc.get("verified"):
        return 0.20, "delivery confirmed to correct address (does not address condition)"
    if dc:
        return 0.05, "delivery record present, unverified"
    return -0.20, "no delivery record"


def _qd_return_policy(items: dict) -> tuple[float, str]:
    pol = _best(items.get("return_policy", []))
    if not pol:
        return 0.0, "no return policy on file"
    if (pol.get("data") or {}).get("supports_claim"):
        return 0.60 if not (pol.get("data") or {}).get("strong") else 0.75, \
            "merchant's own return policy supports the claim"
    return -0.10, "return policy does not cover this claim"


def _qd_customer(items: dict) -> tuple[float, str]:
    photo = _best(items.get("customer_damage_photo", []) + items.get("customer_photo", []))
    stmt = _best(items.get("customer_statement", []))
    qc = _best(items.get("merchant_qc_record", []) + items.get("merchant_packaging_qc", []))
    s = 0.25
    if photo and photo.get("verified"):
        s += 0.25 * photo.get("strength", 0.5)
    if stmt and (stmt.get("data") or {}).get("timely_filing"):
        s += 0.15
    if qc:
        s -= 0.25 * qc.get("strength", 0.5)
    return _clip(s), "customer evidence assessed"


def _nr_delivery_proof(items: dict) -> tuple[float, str]:
    proofs = ["delivery_scan", "signature_proof", "gps_metadata", "delivery_photo"]
    present = [p for p in proofs if items.get(p)]
    verified = [p for p in present if items.get(p)[0].get("verified")]
    best = max((items.get(p)[0].get("strength", 0) for p in verified), default=0.0)
    gps_ok = bool(items.get("gps_metadata") and (items["gps_metadata"][0].get("data") or {}).get("near_registered_address")
                  and items["gps_metadata"][0].get("verified"))
    signed = bool(items.get("signature_proof") and items["signature_proof"][0].get("verified"))
    if len(verified) >= 3 and best >= 0.8 and (gps_ok or signed):
        return -1.0, "multi-source VERIFIED delivery proof (scan, GPS, photo/signature)"
    if verified and best >= 0.7:
        return -0.6, "verified delivery proof present"
    if present:
        return -0.25, "delivery evidence present but UNVERIFIED"
    # nothing at all: the merchant's burden of proof is not discharged (AMEX-D11)
    return 0.9, "merchant provided no delivery evidence - burden of proof not discharged"


def _nr_merchant_docs(items: dict) -> tuple[float, str]:
    sr = _best(items.get("shipping_record", []))
    if sr and sr.get("verified"):
        return -0.9, "verified shipping record with carrier tracking"
    if sr:
        return -0.5, "shipping record present"
    return 0.2, "no shipping record"


def _nr_customer(items: dict, delivery_strength: float) -> tuple[float, str]:
    stmt = _best(items.get("customer_statement", []))
    own = (stmt.get("strength", 0.35) if stmt else 0.35)
    s = 0.40 * own - 0.60 * delivery_strength
    return _clip(s), "claim weighed against delivery evidence"


def _nr_txn_context(items: dict, ctx: dict) -> tuple[float, str]:
    if ctx.get("delivery_consistent"):
        return -0.70, "transaction context consistent with completed delivery"
    return 0.0, "no contextual anomalies"


def _ba_transaction_pattern(items: dict, ctx: dict) -> tuple[float, str]:
    tr = _best(items.get("transaction_records", []))
    data = (tr.get("data") if tr else None) or {}
    if data.get("duplicate_detected"):
        return 0.95, ("duplicate pattern: same merchant, same amount, "
                      f"{data.get('delta_seconds', 'near-identical')}s apart, single order reference")
    if ctx.get("refund_confirmed_not_settled"):
        return 0.20, "original transaction verified; refund flow incomplete"
    return 0.0, "no anomalous pattern"


def _ba_network_records(items: dict) -> tuple[float, str]:
    auth = _best(items.get("authorization_records", []))
    settle = _best(items.get("settlement_status", []))
    if auth and (auth.get("data") or {}).get("two_authorizations_one_order"):
        return 0.80, "network records show two authorizations for one order"
    if settle:
        st = (settle.get("data") or {}).get("status")
        if st == "settled":
            return -0.60, "settlement confirms merchant credit posted"
        if st == "initiated_not_settled":
            return 0.30, "refund initiated but not settled - settlement proof needed"
    return 0.10, "network records reviewed"


def _ba_merchant_docs(items: dict) -> tuple[float, str]:
    orders = _best(items.get("order_records", []))
    refund_conf = _best(items.get("merchant_refund_confirmation", []))
    if refund_conf and refund_conf.get("verified"):
        return 0.70, "merchant refund confirmation with reference"
    if orders and (orders.get("data") or {}).get("single_order"):
        return 0.50, "merchant order records show a single order"
    return 0.0, "no merchant documentation"


def _ba_customer(items: dict) -> tuple[float, str]:
    stmt = _best(items.get("customer_statement", []))
    if not stmt:
        return 0.0, "no customer statement"
    s = 0.35 + (0.25 if (stmt.get("data") or {}).get("statement_matches_records") else 0.0)
    return _clip(s), "customer statement assessed"


def _fr_auth(items: dict) -> tuple[float, str]:
    auth = _best(items.get("authentication_status", []))
    data = (auth.get("data") if auth else None) or {}
    if data.get("authenticated") is False:
        return 0.70, "transaction was not authenticated (no OTP/3DS)"
    if data.get("authenticated"):
        return -0.50, "transaction was strongly authenticated"
    return 0.0, "authentication status unknown"


def _fr_device_location(items: dict) -> tuple[float, str]:
    dev = _best(items.get("device_fingerprint", []))
    loc = _best(items.get("transaction_location", []))
    s, notes = 0.0, []
    if dev and (dev.get("data") or {}).get("unknown_device"):
        s += 0.35
        notes.append("unknown device")
    if loc and (loc.get("data") or {}).get("city_mismatch"):
        s += 0.25
        notes.append("location mismatch")
    return _clip(s), ", ".join(notes) or "device/location consistent with history"


def _fr_spending(items: dict) -> tuple[float, str]:
    sp = _best(items.get("spending_history", []))
    if sp and (sp.get("data") or {}).get("atypical"):
        return 0.30, "transaction atypical vs. spending history (context only)"
    return 0.0, "spending pattern typical"


def _fr_merchant_docs(items: dict) -> tuple[float, str]:
    resp = _best(items.get("merchant_response", []))
    if resp:
        return -0.30, "merchant supplied counter-evidence"
    return 0.0, "merchant has not responded"


def _sp_service_proof(items: dict) -> tuple[float, str]:
    ci = items.get("checkin_record")
    if not ci:
        return 0.35, "no check-in / usage record found"
    rec = ci[0]
    if rec.get("verified") and (rec.get("data") or {}).get("checked_in"):
        return -0.85, "verified check-in record contradicts the claim"
    return 0.15, "check-in record inconclusive"


def _sp_merchant_docs(items: dict) -> tuple[float, str]:
    booking = _best(items.get("booking_record", []))
    resp = _best(items.get("merchant_response", []))
    if booking and resp:
        return 0.10, "booking on file; merchant asserts service terms"
    if booking:
        return 0.20, "booking on file; merchant has not responded"
    return 0.30, "merchant records incomplete"


def _sp_customer(items: dict) -> tuple[float, str]:
    stmt = _best(items.get("customer_statement", []))
    return (0.40, "customer statement assessed") if stmt else (0.0, "no statement")


def _sp_communication(items: dict) -> tuple[float, str]:
    comm = _best(items.get("communication_history", []))
    if comm and (comm.get("data") or {}).get("accounts_conflict"):
        return -0.10, "customer and merchant accounts conflict in writing"
    return 0.0, "no communication record"


# --------------------------------------------------------------------------
# category dispatch
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# What counts as "merchant documentation" for this dispute
# --------------------------------------------------------------------------
# It used to be a constant. `create_dispute` wrote ctx["merchant_doc_items"] =
# ["merchant_packaging_qc"] for every QD case, and _qd_merchant_docs counted
# against exactly that. QD-04 asks the merchant for `merchant_qc_record` and
# `warranty_terms` and never mentions packaging QC - so a merchant who uploaded
# everything they were asked for was scored "merchant documentation 0/1
# provided", and the customer watched the case escalate for want of documents
# that had already arrived.
#
# Two lists, no coupling: one decided what to ASK for (evidence_rules.yaml), the
# other decided what to COUNT. They are now the same list. Whatever the rules
# say the merchant owes for this dispute type is what the score measures.
#
# Items another dimension already scores are excluded, so nothing is counted
# twice and nothing requested is ignored.
_SCORED_BY_ANOTHER_DIMENSION = {
    "QD": {"customer_damage_photo", "customer_photo", "customer_statement",
           "delivery_confirmation", "delivery_scan", "delivery_photo",
           "return_policy", "product_listing", "sku_record",
           "packaging_label", "merchant_catalogue"},
    "NR": {"delivery_scan", "signature_proof", "gps_metadata", "delivery_photo",
           "customer_statement", "delivery_confirmation"},
    "BA": {"transaction_records", "original_transaction", "authorization_records",
           "settlement_status", "customer_statement"},
    "FR": {"authentication_status", "device_fingerprint", "transaction_location",
           "spending_history", "customer_statement"},
    "AR": {"authorization_records", "settlement_status", "customer_statement"},
    "SP": {"booking_record", "checkin_record", "cancellation_record",
           "communication_history", "customer_statement"},
}


def merchant_doc_items(category: str, collection: dict, ctx: dict) -> list[str]:
    """The merchant-sourced items this dispute type actually asks for.

    ``ctx["merchant_doc_items"]`` still wins when set: the curated cases pin it
    explicitly and their ground-truth outcomes were established against it.
    Everything else derives from the requirements the parties were shown.
    """
    explicit = ctx.get("merchant_doc_items")
    if explicit:
        return list(explicit)
    skip = _SCORED_BY_ANOTHER_DIMENSION.get(category, set())
    items = [r["item"] for r in (collection.get("required") or [])
             if (r.get("source") == "merchant") and r["item"] not in skip]
    # A category with no merchant-sourced paperwork of its own still needs a
    # denominator; the merchant's written response is the minimum they owe.
    return items or ["merchant_response"]


def _dimension_signals(category: str, items: dict, ctx: dict,
                       collection: dict | None = None) -> dict[str, tuple[float, str]]:
    claim = ctx.get("claim", "damage")
    collection = collection or {}
    if category == "QD":
        merchant_required = merchant_doc_items(category, collection, ctx)
        return {
            "product_condition": _qd_product_condition(items, ctx),
            "merchant_documentation": _qd_merchant_docs(items, merchant_required),
            "delivery_proof": _qd_delivery(items),
            "return_policy": _qd_return_policy(items),
            "customer_evidence": _qd_customer(items),
        }
    if category == "NR":
        delivery_strength = 0.0
        dp = _nr_delivery_proof(items)
        if dp[0] <= -0.6:
            delivery_strength = 0.9
        elif dp[0] < 0:
            delivery_strength = 0.35
        return {
            "delivery_proof": dp,
            "merchant_documentation": _nr_merchant_docs(items),
            "customer_evidence": _nr_customer(items, delivery_strength),
            "transaction_context": _nr_txn_context(items, ctx),
        }
    if category == "BA":
        return {
            "transaction_pattern": _ba_transaction_pattern(items, ctx),
            "network_records": _ba_network_records(items),
            "merchant_documentation": _ba_merchant_docs(items),
            "customer_evidence": _ba_customer(items),
        }
    if category == "FR":
        return {
            "authentication_context": _fr_auth(items),
            "device_location_context": _fr_device_location(items),
            "spending_pattern": _fr_spending(items),
            "merchant_documentation": _fr_merchant_docs(items),
        }
    if category == "AR":
        # These four keys must match configuration/decision.yaml `weights.AR`
        # exactly. They did not: the config weighted `network_records` at 0.15
        # and the engine never produced it, so run() substituted a 0.0 signal
        # and fifteen percent of every authorisation decision was a constant
        # zero. Meanwhile `device_location_context` WAS computed and had no
        # weight, so its signal was discarded. tests/test_decision.py now pins
        # the two lists together.
        #
        # network_records is the right dimension to keep: an authorisation
        # dispute turns on the authorisation and settlement records, which is
        # exactly what _ba_network_records reads. Where the customer was
        # standing is a fraud question, not an authorisation one.
        return {
            "authorization_context": _fr_auth(items),
            "network_records": _ba_network_records(items),
            "merchant_documentation": _fr_merchant_docs(items),
            "customer_evidence": _ba_customer(items),
        }
    if category == "SP":
        return {
            "service_delivery_proof": _sp_service_proof(items),
            "merchant_documentation": _sp_merchant_docs(items),
            "customer_evidence": _sp_customer(items),
            "communication_context": _sp_communication(items),
        }
    raise ValueError(f"unknown category {category}")


def action_for_score(score: float, thresholds: list[dict]) -> str:
    for band in thresholds:
        lo = band.get("min_score", -1.01)
        hi = band.get("max_score", 1.01)
        if score >= lo and score < hi:
            return band["action"]
    return "ESCALATE_TO_ANALYST"


# Which requested items each dimension is actually reading. Used to drop
# dimensions this dispute type never asks anyone for - see `_applicable_weights`.
_DIMENSION_ITEMS = {
    "product_condition": {"customer_damage_photo", "customer_photo", "sku_record",
                          "packaging_label", "merchant_catalogue", "product_listing"},
    "delivery_proof": {"delivery_confirmation", "delivery_scan", "delivery_photo",
                       "signature_proof", "gps_metadata", "shipping_record"},
    "return_policy": {"return_policy"},
    "customer_evidence": {"customer_statement", "customer_photo",
                          "customer_damage_photo", "communication_history"},
    "transaction_context": {"transaction_records", "original_transaction"},
    "transaction_pattern": {"transaction_records", "original_transaction"},
    "network_records": {"authorization_records", "settlement_status",
                        "refund_reference"},
    "authentication_context": {"authentication_status", "authorization_records"},
    "authorization_context": {"authentication_status", "authorization_records"},
    "device_location_context": {"device_fingerprint", "transaction_location"},
    "spending_pattern": {"spending_history"},
    "service_delivery_proof": {"booking_record", "checkin_record",
                               "cancellation_record"},
    "communication_context": {"communication_history"},
    # merchant_documentation is derived from the requirements themselves, so it
    # is applicable whenever the type asks the merchant for anything at all.
}


def _applicable_weights(weights: dict, collection: dict) -> dict:
    """Drop dimensions this dispute type asks nobody for, and renormalise.

    QD-04 requires a customer photo, a QC record and warranty terms - and
    nothing else. But the QD weight table also carries `delivery_proof` (0.10)
    and `return_policy` (0.20), so a QD-04 case was permanently docked for a
    delivery record and a returns policy that no party had been asked to
    produce: thirty percent of the weight spent on absent evidence that could
    never arrive. The score has to be computed over the evidence the dispute
    actually calls for, or it is measuring the requirements rather than the case.

    Remaining weights are renormalised to sum to 1.0 so a score means the same
    thing whatever the dispute type, and the thresholds keep their meaning.
    """
    required = {r["item"] for r in (collection.get("required") or [])}
    if not required:
        return weights
    keep = {}
    for dim, w in weights.items():
        items = _DIMENSION_ITEMS.get(dim)
        if items is None or (items & required):
            keep[dim] = w
    total = sum(keep.values())
    if not keep or total <= 0:
        return weights
    return {d: round(w / total, 4) for d, w in keep.items()}


def run(category: str, evidence_bundle: list[dict], collection: dict,
        integrity: dict, classification: dict, ctx: dict | None = None) -> dict:
    ctx = ctx or {}
    cfg = config.decision_config()
    weights = _applicable_weights(cfg["weights"][category], collection)
    items = _by_item(evidence_bundle)

    signals = _dimension_signals(category, items, ctx, collection)
    contributions = {}
    score = 0.0
    for dim, weight in weights.items():
        s, note = signals.get(dim, (0.0, "no evidence for this dimension"))
        contrib = round(weight * s, 4)
        contributions[dim] = {"weight": weight, "signal": round(s, 3),
                              "contribution": contrib, "note": note}
        score += contrib
    score = round(_clip(score), 3)

    # integrity: advisory. It may force ESCALATE; it may NEVER force a deny.
    integrity_override = None
    raw_action = action_for_score(score, cfg["thresholds"])
    action = raw_action

    # missing CRITICAL evidence can never auto-resolve
    if collection.get("missing_critical"):
        lean_min = cfg.get("missing_critical_policy", {}).get("card_member_lean_min", 0.20)
        if action in ("AUTO_APPROVE", "REQUEST_MORE_EVIDENCE") or score >= lean_min:
            action = "REQUEST_MORE_EVIDENCE"
        elif action != "ESCALATE_TO_ANALYST":
            action = "ESCALATE_TO_ANALYST"
    if integrity.get("flag") and action in ("AUTO_APPROVE", "AUTO_DENY", "REPRESENT",
                                            "REQUEST_MORE_EVIDENCE"):
        action = "ESCALATE_TO_ANALYST"
        integrity_override = ("Integrity flag raised - automated decision withheld, "
                              "human review required (advisory engine never denies).")

    # confidence model
    ccfg = cfg["confidence"]
    completeness = collection.get("weighted_completeness", collection.get("completeness", 0.0))
    strength_comp = min(1.0, abs(score) / ccfg["decisive_score"])
    integrity_comp = 1.0 - float(integrity.get("suspicion_score", 0.0))
    cls_conf = min(float(classification.get("confidence", 0.5)),
                   float(ccfg.get("classification_input_cap", 1.0)))
    confidence = (ccfg["w_classification"] * cls_conf
                  + ccfg["w_completeness"] * completeness
                  + ccfg["w_score_strength"] * strength_comp
                  + ccfg["w_integrity"] * integrity_comp)
    if collection.get("missing_critical"):
        confidence *= 0.85                      # missing critical evidence lowers certainty
    if action == "REQUEST_MORE_EVIDENCE":
        confidence = min(confidence, 0.62)      # confidence in an RME is capped
    if action == "ESCALATE_TO_ANALYST":
        confidence = confidence * 0.79          # uncertainty discount for escalations
    confidence = round(min(0.95, confidence), 3)

    refund = None
    if action == "AUTO_APPROVE":
        refund = ctx.get("amount_at_risk")
        if ctx.get("partial_refund"):
            refund = ctx["partial_refund"]

    return {
        "score": score,
        "action": action,
        "raw_action": raw_action,
        "integrity_override": integrity_override,
        "confidence": confidence,
        "contributions": contributions,
        "refund_amount": refund,
        "thresholds": cfg["thresholds"],
    }
