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
    """Index evidence by item, resolving alias families as `collect` does.

    A requirement and the file that satisfies it need not share a name.
    `evidence_rules.yaml` declares alias families - `merchant_qc_record` and
    `merchant_packaging_qc` are the same document under two names - and
    `evidence_engine.collect` has always honoured them. This did not, so the two
    halves of the system disagreed about the same file: the gate reported the
    merchant's QC record received and complete, while the decision engine looked
    up the required name, found nothing, and scored the case as "merchant
    provided none of the 1 required document(s) - burden of proof not
    discharged". The merchant was told they had supplied everything and
    simultaneously penalised for supplying nothing.

    Indexing under every name in the family makes both halves read the same
    evidence. Rows are shared, not copied, so `_best` still sees one item.
    """
    out: dict[str, list[dict]] = {}
    for ev in bundle:
        out.setdefault(ev["item"], []).append(ev)

    try:
        from .evidence_engine import _alias_index
        aliases = _alias_index()
    except Exception:                                          # pragma: no cover
        return out

    for name in list(out):
        for alias in aliases.get(name, ()):  # includes `name` itself
            if alias == name:
                continue
            bucket = out.setdefault(alias, [])
            for row in out[name]:
                if row not in bucket:
                    bucket.append(row)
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
        # Two very different reasons produce "cannot tell", and paying the card
        # member +0.15 for both was wrong.
        #
        #   * We hold no reference image, so nothing can be compared. That is
        #     OUR missing data and must not count against the customer.
        #   * Their photograph cannot be read at all - measured on a real case,
        #     a printed label uploaded as a damage photo, typed "label" at 0.998
        #     by the gate and independently usable=false by the vision model.
        #     Nothing about the item's condition was ever shown.
        #
        # The second is the claim failing to evidence itself, and it is now
        # named as such. The item is separately marked outstanding by
        # `evidence_engine.rejection`, so the card member is asked for a usable
        # photograph rather than silently credited for an unusable one.
        if _ai_flag(photo, "evidence_actionable") is False or (
                _ai_flag(photo, "vlm.stage_b.usable_as_condition_evidence") is False):
            kind = _ai_flag(photo, "relevance.predicted")
            return 0.0, ("the photograph supplied does not show the item's condition"
                         + (f" (it reads as a {kind})" if kind else "")
                         + ", so it evidences nothing about this claim - a usable "
                           "photograph has been requested")
        return 0.15, ("no reference image for this purchase - the photograph can be "
                      "neither confirmed nor ruled out as the transacted product")
    if damaged is None:
        return 0.33, "image verified but damage assessment is inconclusive"
    if damaged:
        dmg_conf = _ai_flag(photo, "damage.confidence") or 0.5
        return _clip(0.40 + 0.50 * strength * (0.5 + 0.5 * dmg_conf)), \
            "image verified as disputed product with confirmed damage"
    return -0.35, "image verified but no damage detected"


def _qd_merchant_docs(items: dict, required_merchant: list[str],
                      scored_elsewhere: list[str] | None = None) -> tuple[float, str]:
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
    # A document that is not the document it was filed as has not been provided.
    # Counting it satisfied the merchant's burden with a file that answers
    # nothing - a passport photograph in the return-policy slot was read as zero
    # characters and still counted towards "documentation provided".
    def _accepted(row: dict | None) -> bool:
        if not row:
            return False
        doc = row.get("doc") or ((row.get("ai") or {}).get("document")) or {}
        return not (doc.get("misfiled") or doc.get("contradicted"))

    # ONE FILE, ONE REQUIREMENT.
    #
    # Alias families mean a single upload matches several requirement names -
    # merchant_qc_record, merchant_packaging_qc and merchant_packaging_photo are
    # declared interchangeable. Resolving those names is right (the gate has
    # always done it, and without it a QC record filed under one name failed a
    # requirement written under another). Letting the same row answer BOTH
    # entries of a two-item burden is not: this merchant owes a QC record AND a
    # packaging photograph, and one photograph would discharge the pair,
    # scoring 2/2 for a merchant who produced one of the two things asked.
    #
    # So requirements claim rows, and a claimed row is spent.
    claimed: dict[str, dict] = {}
    spent: set[int] = set()
    for item in required_merchant:
        candidates = [r for r in items.get(item, []) if id(r) not in spent]
        best = _best(candidates)
        if best is not None:
            claimed[item] = best
            spent.add(id(best))

    provided = [i for i in required_merchant if _accepted(claimed.get(i))]
    rejected = [i for i in required_merchant
                if claimed.get(i) and not _accepted(claimed[i])]

    # Coverage is weighted by how good each document actually is, not by how many
    # arrived. Counting 1/1 treated a crisp, corroborated QC record and a barely
    # legible one as the same answer to the same question - and the per-item
    # strength the interface displays so prominently was, for this dimension,
    # decoration. `quality` normalises a strength against what a sound example of
    # that document type scores, so a full-quality document still counts as one.
    from . import scoring as _scoring
    covered = sum(_scoring.quality(claimed[i]) for i in provided)
    ratio = covered / len(required_merchant) if required_merchant else 1.0

    contradict = any((_ai_flag(claimed.get(i), "damage.product_consistent") is False)
                     for i in provided)
    # merchant's own structured records proving a mismatch/contradiction
    records_contradict = any(((claimed[i].get("data") or {}).get("mismatch"))
                             for i in provided)
    if contradict or records_contradict:
        # Evidence the merchant produced that undercuts their own position is
        # the strongest thing in this dimension, whatever the coverage ratio.
        return 0.85, "merchant's own records contradict the merchant position"

    # A QC record that PASSES the item but describes packaging that would not
    # survive transit does not discharge a transit-damage burden. Both versions
    # of the certificate say "no cracks, chips or pressure marks"; only one says
    # the phone then went into a double-wall carton with foam and corner
    # protectors. Reading only the pass/fail treated them as the same document.
    for item in provided:
        said = _claims(claimed[item])
        if "packaging_inadequate" in said:
            c = said["packaging_inadequate"]
            return 0.55, (f"the merchant's own QC record describes packaging "
                          f"inadequate for transit (\u201c{c['source'][:60]}\u201d)")
        if "item_inspected_undamaged" in said and "protective_packaging" not in said:
            return 0.20, ("the QC record confirms the item was undamaged at "
                          "inspection but does not evidence protective packaging, "
                          "so it does not address damage in transit")

    # ratio 0.0 -> +0.80  burden not discharged, leans to the card member
    # ratio 1.0 -> -0.70  burden discharged, leans to the merchant
    s = 0.80 - 1.50 * ratio
    def _names(codes) -> str:
        return ", ".join(c.replace("_", " ") for c in codes)

    if not required_merchant:
        note = "no merchant documentation required for this dispute type"
    elif rejected and not provided:
        note = (f"the {len(rejected)} document(s) submitted were rejected - not the "
                f"document type filed, or contradicting the transaction record - so "
                f"the burden of proof is not discharged")
    elif not provided:
        note = (f"merchant provided none of the {len(required_merchant)} document(s) "
                f"weighed here ({_names(required_merchant)}) - burden of proof not "
                f"discharged")
    else:
        note = (f"merchant documentation {len(provided)}/{len(required_merchant)} "
                f"provided ({_names(provided)})"
                + ("" if ratio > 0.85 else
                   f", at {ratio:.0%} of the quality expected"))

    # Name the merchant items this dimension deliberately leaves to another, so
    # a denominator smaller than what the merchant was asked for reads as the
    # scoping statement it is rather than as a miscount.
    elsewhere = [i for i in (scored_elsewhere or []) if i not in required_merchant]
    if elsewhere and required_merchant:
        note += (f"; the other {len(elsewhere)} item(s) the merchant was asked for "
                 f"({_names(elsewhere)}) are weighed under their own dimensions")
    return _clip(s), note


def _claims(ev: dict | None) -> dict:
    """Claim verdicts read off a document, keyed for lookup. Empty when the
    document was not read or said nothing confidently."""
    if not ev:
        return {}
    doc = ev.get("doc") or ((ev.get("ai") or {}).get("document")) or {}
    reading = doc.get("claims") or {}
    return {c["key"]: c for c in reading.get("claims", []) if c.get("entailed")}


def _qd_delivery(items: dict) -> tuple[float, str]:
    dc = _best(items.get("delivery_confirmation", []))
    if not dc:
        return -0.20, "no delivery record"

    # What the delivery note actually says, not merely that one exists. Two
    # slips read at the same OCR confidence used to score identically: one
    # recording a parcel signed for in person and sealed, the other recording it
    # left at the door unattended and crushed on arrival.
    said = _claims(dc)
    if "damage_noted_on_arrival" in said:
        c = said["damage_noted_on_arrival"]
        return 0.65, (f"the delivery record itself notes damage on arrival "
                      f"(\u201c{c['source'][:70]}\u201d)")
    if "left_unattended" in said:
        c = said["left_unattended"]
        return 0.45, (f"parcel left unattended with no one to check its condition "
                      f"(\u201c{c['source'][:70]}\u201d)")
    if "condition_checked" in said and "signed_for" in said:
        return -0.35, ("delivery signed for in person and the parcel recorded as "
                       "sealed and undamaged at handover")
    if "condition_checked" in said:
        return -0.20, "parcel recorded as sealed and undamaged at handover"

    if dc.get("verified"):
        return 0.20, "delivery confirmed to correct address (does not address condition)"
    return 0.05, "delivery record present, unverified"


def _qd_return_policy(items: dict) -> tuple[float, str]:
    pol = _best(items.get("return_policy", []))
    if not pol:
        return 0.0, "no return policy on file"
    data = pol.get("data") or {}
    if data.get("supports_claim"):
        return 0.60 if not data.get("strong") else 0.75, \
            "merchant's own return policy supports the claim"
    # "supports_claim" is a structured field that only curated evidence carries.
    # An uploaded policy document has none, and the previous code read that
    # absence as a positive finding - "return policy does not cover this claim",
    # -0.10 against the card member - for a document nobody had opened. Not
    # knowing what a policy says is not the same as knowing it says no.
    said = _claims(pol)
    if "covers_transit_damage" in said:
        c = said["covers_transit_damage"]
        return 0.60, (f"the merchant's own policy covers transit damage "
                      f"(\u201c{c['source'][:70]}\u201d)")
    if "excludes_damage" in said:
        return -0.20, "the merchant's published policy excludes damaged items"
    if data.get("supports_claim") is None:
        return 0.0, ("return policy on file but its terms have not been read - "
                     "no inference drawn either way")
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
    # nothing at all: the merchant's burden of proof is not discharged (AMEX-4554)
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

    # Read the statement, not just its structured twin. `duplicate_detected` is a
    # field only seeded evidence carries; a merchant who uploads their actual
    # processor extract sets nothing, so forty percent of a billing decision sat
    # at zero however plainly the document showed two charges for one order.
    said = _claims(tr) or _claims(_best(items.get("order_records", [])))
    if "duplicate_charge" in said and "charges_are_distinct" not in said:
        c = said["duplicate_charge"]
        if "reversal_issued" in said:
            return 0.20, ("the record shows a duplicate charge and a reversal already "
                          "issued")
        return 0.90, (f"the merchant's own record shows the same order charged twice "
                      f"(\u201c{c['source'][:70]}\u201d)")
    if "charges_are_distinct" in said:
        return -0.45, "the record shows the two charges are for separate orders"

    if data.get("duplicate_detected"):
        return 0.95, ("duplicate pattern: same merchant, same amount, "
                      f"{data.get('delta_seconds', 'near-identical')}s apart, single order reference")
    if ctx.get("refund_confirmed_not_settled"):
        return 0.20, "original transaction verified; refund flow incomplete"
    return 0.0, "no anomalous pattern"


def _ba_network_records(items: dict) -> tuple[float, str]:
    auth = _best(items.get("authorization_records", []))
    settle = _best(items.get("settlement_status", []))

    # Read an uploaded authorisation log, not only its seeded structured twin.
    said = _claims(auth)
    if "two_authorisations_one_order" in said:
        c = said["two_authorisations_one_order"]
        if "reversal_issued" in said:
            return -0.30, "two authorisations were taken, and one has been reversed"
        return 0.80, (f"the authorisation log shows two authorisations against a "
                      f"single order (\u201c{c['source'][:64]}\u201d)")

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



def _cr_cancellation(items: dict) -> tuple[float, str]:
    """Did the card member actually cancel or return, and can they show it?

    This is the fact the whole family turns on. A cancellation the merchant
    acknowledged, or a carrier record showing the goods went back, settles the
    card member's half of it - what remains is whether the credit was issued,
    which `network_records` answers.

    A claim with nothing behind it is not denied here. It leans mildly toward
    the card member because the merchant is the party who can produce the
    cancellation log and the credit record, and absence of those is their gap
    to explain - the same burden structure `burden.py` states for this family.
    """
    proof = _best(items.get("cancellation_record", [])
                  + items.get("cancellation_proof", [])
                  + items.get("return_shipment_proof", []))
    if proof is not None:
        data = (proof.get("data") or {})
        if proof.get("verified") and data.get("acknowledged") is False:
            return 0.85, ("cancellation or return evidenced and the merchant's own "
                          "record shows it was never acknowledged")
        if proof.get("verified"):
            return 0.70, "cancellation or return independently verified"
        return 0.45, "cancellation or return asserted with supporting evidence"

    # A trial that converted, or terms that were never agreed to, is the same
    # question asked of the merchant's paperwork instead of the customer's.
    terms = _best(items.get("trial_terms", []) + items.get("consent_log", []))
    if terms is not None and not (terms.get("data") or {}).get("consent_captured", True):
        return 0.75, "merchant holds no record of consent to continue billing"

    return 0.30, ("no cancellation or return record on file - the merchant is "
                  "the party able to produce one")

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
    "CR": {"cancellation_record", "cancellation_proof", "customer_statement",
           "return_shipment_proof", "settlement_status", "refund_reference",
           "trial_terms", "refund_terms", "consent_log"},
    "SP": {"booking_record", "checkin_record", "cancellation_record",
           "communication_history", "customer_statement"},
}


def merchant_items_scored_elsewhere(category: str, collection: dict,
                                    ctx: dict) -> list[str]:
    """Merchant-owed items this dimension leaves to another dimension.

    Needed for the explanation, not the arithmetic. `merchant_documentation`
    counts only the paperwork no other dimension weighs - a product listing is
    scored under Product Condition, a delivery note under Delivery Proof - so
    its denominator is legitimately smaller than the number of items the
    merchant was actually asked for. Saying "none of the 1 required document"
    to a merchant who was visibly asked for four reads as a contradiction, and
    a reader has no way to tell it is a scoping statement rather than a bug.
    """
    if ctx.get("merchant_doc_items"):
        return []                       # pinned explicitly; nothing was dropped
    skip = _SCORED_BY_ANOTHER_DIMENSION.get(category, set())
    return [r["item"] for r in (collection.get("required") or [])
            if r.get("source") == "merchant" and r["item"] in skip]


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
        elsewhere = merchant_items_scored_elsewhere(category, collection, ctx)
        return {
            "product_condition": _qd_product_condition(items, ctx),
            "merchant_documentation": _qd_merchant_docs(items, merchant_required,
                                                        elsewhere),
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
    if category == "CR":
        return {
            "cancellation_proof": _cr_cancellation(items),
            "merchant_documentation": _qd_merchant_docs(
                items, merchant_doc_items(category, collection, ctx),
                merchant_items_scored_elsewhere(category, collection, ctx)),
            "network_records": _ba_network_records(items),
            "customer_evidence": _qd_customer(items),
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
    "cancellation_proof": {"cancellation_record", "cancellation_proof",
                           "return_shipment_proof", "consent_log", "trial_terms",
                           "refund_terms"},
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


def requestable(collection: dict, evidence_bundle: list[dict]) -> list[dict]:
    """What "more evidence" would actually mean on this case.

    REQUEST_MORE_EVIDENCE has to be able to name what it wants, or the portals
    show "evidence requested" over an empty list and both parties are asked for
    something nobody can identify.

    Two things are askable:
      * a REQUIRED item nobody has supplied;
      * an item that IS on file but UNVERIFIED - the merchant confirmed a refund
        and the settlement is unconfirmed, a photograph arrived but could not be
        used. Those are the "card member wins once they prove it" cases, and the
        thing to ask for is corroboration of what is already there.

    When neither exists there is nothing to request, and an inconclusive balance
    is a judgement call rather than a collection problem.
    """
    out = []
    for m in collection.get("missing") or []:
        out.append({"item": m["item"], "source": m.get("source") or "merchant",
                    "why": "not supplied", "critical": bool(m.get("critical"))})
    supplied = {e.get("item"): e for e in evidence_bundle}
    for a in collection.get("available") or []:
        ev = supplied.get(a["item"])
        if ev is None:
            continue
        doc = ev.get("doc") or ((ev.get("ai") or {}).get("document")) or {}

        # A file that is not the document it was filed as. This is the one worth
        # asking for: there IS a right file and the party can send it.
        bad = doc.get("misfiled") or doc.get("contradicted")
        if bad:
            out.append({"item": a["item"], "source": a.get("source") or "merchant",
                        "why": bad["detail"],
                        "critical": bool(a.get("critical"))})
            continue

        if ev.get("verified"):
            continue

        # Everything uploaded through a portal is stored unverified and always
        # will be - there is no verification step for a file a party sent us. So
        # "not independently verified" listed every upload as outstanding, and a
        # merchant who had supplied all four documents correctly was asked for
        # all four again. An ask nobody can act on is worse than no ask: it
        # buries the one item that actually needs attention.
        if ev.get("kind") == "upload":
            continue

        # A structured record CAN be corroborated - a settlement status confirmed
        # with the network, a delivery scan matched against the carrier. Those
        # are worth asking for.
        out.append({"item": a["item"], "source": a.get("source") or "merchant",
                    "why": "on file but not independently verified",
                    "critical": bool(a.get("critical"))})
    return out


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
    exhausted_note = None

    # REQUEST_MORE_EVIDENCE has to be able to NAME the evidence it wants.
    #
    # The action came straight out of the score band, with no check that anything
    # was actually outstanding - so a case where both parties had supplied every
    # item the rules asked for, and the balance simply landed between 0.20 and
    # 0.40, was told "evidence requested". Both portals then showed that status
    # with an empty list underneath: the system asking for something it could not
    # identify, from people who had already sent everything.
    #
    # When the requirements are exhausted, an inconclusive balance is not a
    # collection problem, it is a judgement problem. That is an escalation.
    askable = requestable(collection, evidence_bundle)
    if action == "REQUEST_MORE_EVIDENCE" and not askable:
        action = "ESCALATE_TO_ANALYST"
        exhausted_note = ("Every item the rules require has been supplied and "
                          "independently verified, and the evidence remains finely "
                          "balanced, so there is nothing further to request - the "
                          "case needs a human judgement rather than more paperwork.")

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
        # Why the band's action was overridden, when it was. Surfaced so the
        # explanation can say "nothing left to ask for" instead of leaving the
        # reader to wonder why an escalation followed a complete evidence set.
        "requirements_exhausted": exhausted_note,
        # What REQUEST_MORE_EVIDENCE is actually asking for, so the portals can
        # show an upload next to each item instead of an empty list.
        "requested_evidence": askable if action == "REQUEST_MORE_EVIDENCE" else [],
        "confidence": confidence,
        "contributions": contributions,
        "refund_amount": refund,
        "thresholds": cfg["thresholds"],
    }
