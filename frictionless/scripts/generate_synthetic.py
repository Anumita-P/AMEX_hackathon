#!/usr/bin/env python3
"""Synthetic dispute dataset generator (evaluation + analytics).

Default 10,000 records, seeded RNG (reproducible). Ground-truth labels are
constructed FIRST (independent of the engine); the engine then runs over the
generated evidence, so dashboard analytics are genuinely engine-derived.

IMPORTANT: this dataset is for analytics/evaluation only. Curated demo cases
(data/curated_cases.json) are maintained separately for presentation.
"""
from __future__ import annotations

import random
import uuid
from datetime import datetime, timedelta, timezone

from app import db
from app.engines import evidence_engine, scoring, integrity, decision, network_mapping

RNG = random.Random(42)

CITIES = ["Delhi", "Mumbai", "Bengaluru", "Chennai", "Hyderabad", "Pune", "Kolkata", "Jaipur", "Ahmedabad", "Kochi"]
FIRST = ["Aarav", "Vivaan", "Aditi", "Ananya", "Arnav", "Diya", "Ishaan", "Kavya", "Rohan", "Meera",
         "Kabir", "Sara", "Priya", "Arjun", "Rahul", "Neha", "Vikram", "Tara", "Dev", "Zoya"]
LAST = ["Sharma", "Mehta", "Nair", "Iyer", "Bose", "Fernandes", "Rao", "Verma", "Patel", "Kaur",
        "Reddy", "Das", "Joshi", "Malik", "Sen"]
MERCHANT_NAMES = ["ElectroMart", "UrbanKart", "CloudTune Music", "Aurora Home Decor", "GameHive Digital",
                  "SoundMax Audio", "Grand Orchid Hotel", "OakCraft Studio", "TrendSet Apparel", "BookNook",
                  "FitGear Pro", "GadgetHub", "TravelNest", "HomeEssentials", "PlayZone Toys", "FreshBasket",
                  "StyleCraft", "TechVault", "CafeBrew Subscriptions", "AutoParts Direct"]
PRODUCTS = {
    "FR": ["Digital wallet credits", "Electronics", "Gift card", "Subscription"],
    "NR": ["Bluetooth speaker", "Sneakers", "Coffee maker", "Backpack", "Smartwatch"],
    "QD": ["Laptop", "Headphones", "Tablet", "Desk lamp", "Office chair", "Camera"],
    "BA": ["Streaming plan", "Gym membership", "Software licence", "Hotel deposit", "Console game"],
    "AR": ["Streaming plan", "Magazine subscription", "Cloud storage", "Gym membership"],
    "SP": ["Hotel stay", "Concert ticket", "Spa package", "Course enrolment", "Event booking"],
}

TYPE_WEIGHTS = {
    "FR-01": 3, "FR-02": 1, "FR-03": 1, "FR-04": 3, "FR-05": 1, "FR-06": 5,
    "NR-01": 10, "NR-02": 2, "NR-03": 2, "NR-04": 1, "NR-05": 1,
    "QD-01": 8, "QD-02": 4, "QD-03": 4, "QD-04": 4, "QD-05": 2, "QD-06": 1, "QD-07": 2, "QD-08": 1,
    "BA-01": 8, "BA-02": 3, "BA-03": 1, "BA-04": 5, "BA-05": 1, "BA-06": 3, "BA-07": 1,
    "AR-01": 2, "AR-02": 1, "AR-03": 1, "AR-04": 2, "AR-05": 2,
    "SP-01": 4, "SP-02": 2, "SP-03": 2, "SP-04": 1, "SP-05": 1,
}

DESCRIPTIONS = {
    "FR-01": "There is a card present POS transaction I did not authorize. Someone used my card at a store - this is fraud.",
    "FR-02": "A counterfeit card was used to buy things; my real card was with me. This is fraud via a cloned card.",
    "FR-03": "My replacement card never received by me was used fraudulently. The card in the mail was intercepted.",
    "FR-04": "An online transaction I did not make appeared - card not present ecommerce fraud on my account.",
    "FR-05": "Someone accessed my account - I suspect identity theft, these purchases are not me at all.",
    "FR-06": "I don't recognize this transaction and I never made this purchase. My card is with me.",
    "NR-01": "I never received my item. The package was not delivered and no parcel arrived.",
    "NR-02": "Only part of my order arrived - partial shipment, missing items from my order.",
    "NR-03": "My digital goods were not delivered - no access code or download was received.",
    "NR-04": "The courier delivered to the wrong address, not my address at all.",
    "NR-05": "The guaranteed delivery date passed and the item never arrived.",
    "QD-01": "The item arrived damaged. It is cracked and broken in places, damaged in transit.",
    "QD-02": "The product is not as described - it is different from the listing, misleading description.",
    "QD-03": "I received the wrong item, a completely different model than what I ordered.",
    "QD-04": "The product is defective and does not work. It won't turn on, dead on arrival.",
    "QD-05": "Missing parts in the box - accessories missing, the product is incomplete.",
    "QD-06": "I received a counterfeit item, a fake product, not genuine at all.",
    "QD-07": "The quality is far below what was shown - cheap material, substandard product.",
    "QD-08": "The goods arrived expired, past their expiry date and spoiled.",
    "BA-01": "I was charged twice for the same thing - a duplicate charge, billed two times for one purchase.",
    "BA-02": "The wrong amount was charged - I was overcharged compared to the agreed price.",
    "BA-03": "Incorrect currency conversion was applied, a dynamic currency conversion error.",
    "BA-04": "Refund not received: my refund was promised and confirmed but refund missing from my statement - credit not applied.",
    "BA-05": "I already paid by cash but was still charged on my card - paid by another method.",
    "BA-06": "I cancelled my subscription but was charged after cancellation - recurring billing continued.",
    "BA-07": "A split payment posting error occurred on my account.",
    "AR-01": "There is an authorization I have no memory of - unknown pre-auth on my card.",
    "AR-02": "The final amount is higher than what I authorized - they charged more than the authorization.",
    "AR-03": "The charge was force posted with no authorization obtained.",
    "AR-04": "My membership keeps charging even though the recurring billing was supposed to stop.",
    "AR-05": "My free trial converted without consent and I was charged for the paid plan.",
    "SP-01": "The service was not provided at all - the hotel stay never happened.",
    "SP-02": "The event was cancelled but I was not refunded for my tickets.",
    "SP-03": "My booking was not honoured - no room was available despite my reservation.",
    "SP-04": "The service was materially below the contracted standard, not what was promised.",
    "SP-05": "My membership access was denied even though my subscription is paid.",
}


def _pick_type() -> str:
    types = list(TYPE_WEIGHTS)
    weights = [TYPE_WEIGHTS[t] for t in types]
    return RNG.choices(types, weights=weights, k=1)[0]


def _amount(category: str) -> float:
    base = {"FR": 14000, "NR": 6000, "QD": 18000, "BA": 5000, "AR": 3000, "SP": 15000}[category]
    return round(base * RNG.uniform(0.3, 4.0), 0)


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _ground_truth_from_latents(tcode: str, lat: dict) -> str:
    """Fair outcome derived from the SAME latent facts the evidence expresses -
    i.e. what a careful human would conclude given these facts."""
    cat = tcode.split("-")[0]
    qm, qc = lat["qm"], lat["qc"]
    if cat == "NR":
        return "MERCHANT" if lat.get("strong_delivery") else (
            "CARD_MEMBER" if qm < 0.35 else "HUMAN_REVIEW")
    if tcode in ("BA-01", "BA-07"):
        return "CARD_MEMBER" if lat.get("duplicate") else "HUMAN_REVIEW"
    if tcode == "BA-04":
        if lat.get("settled"):
            return "MERCHANT"
        return "CARD_MEMBER_AFTER_PROOF" if lat.get("refund_confirmed") else "HUMAN_REVIEW"
    if cat == "BA":
        return "CARD_MEMBER" if qc > 0.55 else "HUMAN_REVIEW"
    if cat in ("FR", "AR"):
        return "CARD_MEMBER" if lat.get("unauthenticated") and qc > 0.5 else "HUMAN_REVIEW"
    if tcode in ("QD-02", "QD-03"):
        return "CARD_MEMBER" if lat.get("mismatch_confirmed") else "HUMAN_REVIEW"
    if cat == "QD":
        if lat.get("damaged") and qm < 0.6:
            return "CARD_MEMBER"
        if qm > 0.7 and not lat.get("damaged"):
            return "MERCHANT"
        return "HUMAN_REVIEW"
    if cat == "SP":
        if lat.get("checked_in"):
            return "MERCHANT"
        return "CARD_MEMBER" if qc > 0.6 and not lat.get("checked_in") else "HUMAN_REVIEW"
    return "HUMAN_REVIEW"


def _build_evidence(tcode: str, qm: float, qc: float) -> tuple[list[dict], dict, dict, dict]:
    """Build evidence rows + decision ctx + integrity ctx consistent with the
    latent qualities qm (merchant evidence quality) and qc (customer claim quality)."""
    cat = tcode.split("-")[0]
    lat: dict = {"qm": qm, "qc": qc}
    ctx: dict = {"claim": "damage", "amount_at_risk": 0}
    ictx = {"prior_disputes_90d": 0 if qc > 0.3 else RNG.randint(1, 3),
            "merchant_dispute_rate_pct": round(RNG.uniform(0.5, 8.0), 1),
            "txn_hour": RNG.choice([1, 2, 3, 4]) if RNG.random() < 0.06 else RNG.randint(8, 22),
            "device_known": RNG.random() > 0.12, "location_matches": RNG.random() > 0.12,
            "prior_cm_merchant_disputes": 1 if RNG.random() < 0.08 else 0}
    ev: list[dict] = []
    S = RNG.random
    rich = RNG.random() < 0.72          # pitch assumption: ~70% have sufficient structured evidence
    lat["evidence_rich"] = rich

    def P(base: float) -> float:        # presence probability, scaled by richness
        return min(1.0, base * (0.99 if rich else 0.42))

    def V(flag) -> int:                 # verification likelihood, scaled by richness
        return int(bool(flag) and (rich or RNG.random() < 0.45))


    if cat == "NR":
        ctx.update(claim="non_receipt", delivery_consistent=qm > 0.55)
        strong = qm > 0.55
        ev += [
            {"item": "customer_statement", "kind": "structured", "source": "card_member",
             "title": "Card member statement", "verified": 1, "data": {"timely_filing": True}},
        ]
        if S() < P(0.98):
            ev.append({"item": "shipping_record", "kind": "document", "source": "merchant",
                       "title": "Shipping record", "verified": V(strong), "data": {}})
        if S() < P(0.97):
            ev.append({"item": "delivery_scan", "kind": "structured", "source": "merchant",
                       "title": "Delivery scan", "verified": V(strong),
                       "data": {"scan_status": "DELIVERED"}})
        if S() < P(0.88):
            ev.append({"item": "gps_metadata", "kind": "structured", "source": "merchant",
                       "title": "GPS metadata", "verified": V(strong),
                       "data": {"near_registered_address": strong}})
        if S() < P(0.85):
            ev.append({"item": "signature_proof", "kind": "structured", "source": "merchant",
                       "title": "Signature proof", "verified": V(strong), "data": {}})
        lat["strong_delivery"] = strong
    elif cat == "QD":
        mismatch = tcode in ("QD-02", "QD-03")
        ctx.update(claim="mismatch" if mismatch else "damage",
                   merchant_doc_items=["merchant_packaging_qc"])
        match_ok = not mismatch
        sev = "severe" if qm < 0.45 else ("moderate" if qm < 0.7 else "none")
        damaged = sev != "none" and qc > 0.4
        ev += [
            {"item": "customer_statement", "kind": "structured", "source": "card_member",
             "title": "Card member statement", "verified": 1, "data": {"timely_filing": qc > 0.3}},
            {"item": "product_listing", "kind": "image", "source": "merchant",
             "title": "Product listing", "verified": 1, "data": {"claim": ctx["claim"]},
             "ai": {"verification": {"match": True, "similarity": 0.85, "image_similarity": 0.86,
                                      "text_similarity": 0.83, "threshold": 0.7, "mode": "demo", "model": "precomputed"},
                    "damage": {"damaged": False, "severity": "none", "severity_score": 0.0,
                               "confidence": 0.7, "product_consistent": True}, "models": {"mode": "demo"}},
             "skip_vision": True},
        ]
        if S() < P(0.95):
            sim = round(0.72 + 0.2 * S(), 2) if match_ok else round(0.35 + 0.2 * S(), 2)
            sev_score = {"none": 0.0, "minor": 0.3, "moderate": 0.6, "severe": 0.9}[sev]
            ev.append({"item": "customer_damage_photo" if not mismatch else "customer_photo",
                       "kind": "image", "source": "card_member", "title": "Customer photo",
                       "verified": 1, "data": {"claim": ctx["claim"]},
                       "ai": {"verification": {"match": match_ok, "similarity": sim,
                                               "image_similarity": sim, "text_similarity": round(sim - 0.03, 2),
                                               "threshold": 0.7, "mode": "demo", "model": "precomputed"},
                              "damage": {"damaged": damaged if not mismatch else False,
                                         "severity": sev if not mismatch else "none",
                                         "severity_score": sev_score if not mismatch else 0.0,
                                         "confidence": round(0.5 + 0.4 * qc, 2),
                                         "product_consistent": match_ok},
                              "models": {"mode": "demo"}},
                       "skip_vision": True})
        if S() < P(0.75):
            ev.append({"item": "delivery_confirmation", "kind": "structured", "source": "merchant",
                       "title": "Delivery confirmation", "verified": 1,
                       "data": {"delivered_to_correct_address": True, "signed": True}})
        if qm > 0.45 and S() < P(0.85):
            ev.append({"item": "merchant_packaging_qc", "kind": "document", "source": "merchant",
                       "title": "Packaging & QC record", "verified": 1, "data": {}})
        if S() < P(0.8):
            ev.append({"item": "return_policy", "kind": "document", "source": "merchant",
                       "title": "Return policy", "verified": 1,
                       "data": {"supports_claim": qc > 0.45, "window_days": 7}})
        if mismatch and S() < P(0.7):
            ev.append({"item": "sku_record", "kind": "structured", "source": "merchant",
                       "title": "SKU record", "verified": 1, "data": {"mismatch": qc > 0.5}})
        lat["damaged"] = damaged and not mismatch
        lat["mismatch_confirmed"] = mismatch and qc > 0.45
    elif cat == "BA":
        dup = tcode in ("BA-01", "BA-07")
        refund = tcode == "BA-04"
        ctx.update(claim="duplicate" if dup else "refund", refund_claim=refund,
                   refund_confirmed_not_settled=refund and qm < 0.6)
        ev.append({"item": "customer_statement", "kind": "structured", "source": "card_member",
                   "title": "Card member statement", "verified": 1,
                   "data": {"statement_matches_records": qc > 0.4, "timely_filing": True}})
        if dup:
            lat["duplicate"] = qc > 0.35
            ev.append({"item": "transaction_records", "kind": "structured", "source": "network",
                       "title": "Transaction records", "verified": 1,
                       "data": {"duplicate_detected": qc > 0.35, "delta_seconds": RNG.randint(1, 60)}})
            ev.append({"item": "authorization_records", "kind": "structured", "source": "network",
                       "title": "Authorization records", "verified": 1,
                       "data": {"two_authorizations_one_order": qc > 0.35}})
            if S() < P(0.92):
                ev.append({"item": "order_records", "kind": "structured", "source": "merchant",
                           "title": "Order records", "verified": 1, "data": {"single_order": True}})
        elif refund:
            ev.append({"item": "original_transaction", "kind": "structured", "source": "network",
                       "title": "Original transaction", "verified": 1, "data": {}})
            lat["refund_confirmed"] = RNG.random() < 0.9
            if lat["refund_confirmed"]:
                ev.append({"item": "merchant_refund_confirmation", "kind": "document", "source": "merchant",
                           "title": "Refund confirmation", "verified": 1, "data": {}})
            ev.append({"item": "settlement_status", "kind": "structured", "source": "network",
                       "title": "Settlement status", "verified": 0,
                       "data": {"status": "settled" if qm > 0.6 else "initiated_not_settled"}})
            lat["settled"] = qm > 0.6
        else:
            ev.append({"item": "transaction_records", "kind": "structured", "source": "network",
                       "title": "Transaction records", "verified": 1, "data": {}})
            if S() < P(0.7):
                ev.append({"item": "receipt_or_invoice", "kind": "document", "source": "merchant",
                           "title": "Invoice", "verified": 1, "data": {}})
    elif cat == "FR":
        ctx.update(claim="fraud")
        ictx.update(txn_hour=RNG.choice([1, 2, 3]) if qc > 0.5 else RNG.randint(9, 21),
                    device_known=qc < 0.5, location_matches=qc < 0.55)
        ev += [
            {"item": "customer_statement", "kind": "structured", "source": "card_member",
             "title": "Card member statement", "verified": 1, "data": {"timely_filing": True}},
            {"item": "transaction_location", "kind": "structured", "source": "network",
             "title": "Transaction location", "verified": 1, "data": {"city_mismatch": qc > 0.5}},
            {"item": "device_fingerprint", "kind": "structured", "source": "network",
             "title": "Device fingerprint", "verified": 1, "data": {"unknown_device": qc > 0.5}},
            {"item": "authentication_status", "kind": "structured", "source": "network",
             "title": "Authentication status", "verified": 1,
             "data": {"authenticated": not (qc > 0.55)}},
        ]
        if S() < P(0.7):
            ev.append({"item": "spending_history", "kind": "structured", "source": "network",
                       "title": "Spending history", "verified": 1, "data": {"atypical": qc > 0.6}})
        lat["unauthenticated"] = qc > 0.55
    elif cat == "AR":
        ctx.update(claim="fraud")
        ev += [
            {"item": "customer_statement", "kind": "structured", "source": "card_member",
             "title": "Card member statement", "verified": 1,
             "data": {"statement_matches_records": qc > 0.4, "timely_filing": True}},
            {"item": "transaction_location", "kind": "structured", "source": "network",
             "title": "Transaction location", "verified": 1, "data": {"city_mismatch": qc > 0.6}},
            {"item": "device_fingerprint", "kind": "structured", "source": "network",
             "title": "Device fingerprint", "verified": 1, "data": {"unknown_device": qc > 0.6}},
            {"item": "authentication_status", "kind": "structured", "source": "network",
             "title": "Authentication status", "verified": 1, "data": {"authenticated": qc < 0.5}},
        ]
        lat["unauthenticated"] = qc >= 0.5
    elif cat == "SP":
        ctx.update(claim="service")
        ev += [
            {"item": "customer_statement", "kind": "structured", "source": "card_member",
             "title": "Card member statement", "verified": 1, "data": {"timely_filing": True}},
            {"item": "booking_record", "kind": "document", "source": "merchant",
             "title": "Booking record", "verified": 1, "data": {}},
        ]
        if S() < P(0.85):
            ev.append({"item": "merchant_response", "kind": "document", "source": "merchant",
                       "title": "Merchant response", "verified": 1, "data": {}})
        if qm > 0.55 and S() < P(0.88):
            ev.append({"item": "checkin_record", "kind": "structured", "source": "merchant",
                       "title": "Check-in record", "verified": 1, "data": {"checked_in": qm > 0.7}})
            lat["checked_in"] = qm > 0.7
        if S() < P(0.65):
            ev.append({"item": "communication_history", "kind": "document", "source": "both",
                       "title": "Communication history", "verified": 1,
                       "data": {"accounts_conflict": abs(qm - qc) < 0.25}})
    return ev, ctx, ictx, lat




def generate(conn, n: int = 10000) -> int:
    members = [(f"CM-S{i:05d}", f"{RNG.choice(FIRST)} {RNG.choice(LAST)}",
                _iso(datetime(2016, 1, 1) + timedelta(days=RNG.randint(0, 3500))), RNG.choice(CITIES),
                "sy•••@example.com") for i in range(250)]
    merchants = [(f"M-S{i:04d}", f"{name} #{i % 7}", cat, round(RNG.uniform(0.5, 8.0), 1),
                  round(RNG.uniform(0.4, 0.95), 2))
                 for i, (name, cat) in enumerate(
                     [(m, RNG.choice(["Retail", "Digital", "Hospitality", "Services"])) for m in MERCHANT_NAMES * 3])]
    for row in members:
        conn.execute("INSERT OR IGNORE INTO card_members VALUES (?,?,?,?,?)", row)
    for row in merchants:
        conn.execute("INSERT OR IGNORE INTO merchants VALUES (?,?,?,?,?)", row)

    start = datetime(2026, 5, 18, tzinfo=timezone.utc)
    batch = []
    for i in range(n):
        tcode = _pick_type()
        cat = tcode.split("-")[0]
        # latent evidence qualities: most real disputes lean clearly to one
        # side; a minority are genuinely contested (-> escalation by design)
        side = RNG.random()
        if side < 0.36:                                  # clearly for the card member
            qc, qm = RNG.uniform(0.62, 1.0), RNG.uniform(0.0, 0.42)
        elif side < 0.60:                                # clearly for the merchant
            qm, qc = RNG.uniform(0.62, 1.0), RNG.uniform(0.0, 0.45)
        else:                                            # genuinely contested
            qc, qm = RNG.uniform(0.25, 0.72), RNG.uniform(0.25, 0.72)
        cm = RNG.choice(members)
        m = RNG.choice(merchants)
        amount = _amount(cat)
        filed = start + timedelta(minutes=RNG.randint(0, 90 * 24 * 60))
        txn = filed - timedelta(hours=RNG.randint(24, 240))
        pid = f"P-S{i:06d}"
        tid = f"T-S{i:06d}"
        did = f"DS-{i:06d}"
        conn.execute("INSERT OR IGNORE INTO products VALUES (?,?,?,?,?,?,?)",
                     (pid, m[0], RNG.choice(PRODUCTS[cat]), f"SKU-{pid}", amount, None, "synthetic product"))
        conn.execute("INSERT INTO transactions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                     (tid, cm[0], m[0], pid, amount, "INR", _iso(txn),
                      f"AUTH-{RNG.randint(100000, 999999)}", "online", "known-device",
                      cm[3], 1 if RNG.random() > 0.1 else 0))
        evidence_rows, ctx, ictx, lat = _build_evidence(tcode, qm, qc)
        ctx["amount_at_risk"] = amount
        gt = _ground_truth_from_latents(tcode, lat)

        reason_code = network_mapping.resolve(tcode, "AMEX", ctx)["reason_code"]
        required = evidence_engine.required_for(tcode)
        collection = evidence_engine.collect(required, evidence_rows)
        scored = scoring.score_all(evidence_rows)
        integ = integrity.run(ictx)
        cls = {"type_code": tcode, "category": cat, "confidence": round(RNG.uniform(0.70, 0.96), 2)}
        dec = decision.run(cat, scored, collection, integ, cls, ctx)

        action = dec["action"]
        if action in ("AUTO_APPROVE", "AUTO_DENY", "REPRESENT"):
            res_min = RNG.randint(3, 15)
        elif action == "REQUEST_MORE_EVIDENCE":
            res_min = RNG.randint(1440, 4320)
        else:
            res_min = RNG.randint(2880, 10080)

        conn.execute(
            "INSERT INTO disputes (id, case_no, card_member_id, merchant_id, transaction_id, description, "
            "dropdown_selection, status, filed_at, internal_type, classification_confidence, "
            "classification_model, network, reason_code, amount_at_risk, integrity_score, integrity_flag, "
            "decision_score, decision_action, decision_confidence, refund_amount, curated, demo_key, "
            "ctx_json, integrity_ctx_json, resolution_minutes, merchant_responded) "
            "VALUES (%s)" % ",".join(["?"] * 21 + ["0", "'synthetic'", "?", "?", "?", "?"]),
            (did, f"DS-2026-{i:05d}", cm[0], m[0], tid, DESCRIPTIONS[tcode], "",
             "RESOLVED" if action in ("AUTO_APPROVE", "AUTO_DENY", "REPRESENT") else "ESCALATED"
             if action == "ESCALATE_TO_ANALYST" else "REQUESTED_EVIDENCE",
             _iso(filed), tcode, cls["confidence"], "synthetic-batch", "AMEX", reason_code,
             amount, integ["suspicion_score"], int(integ["flag"]), dec["score"], action,
             dec["confidence"], dec["refund_amount"], db.jdumps(ctx), db.jdumps(ictx),
             res_min, int(RNG.random() < 0.55)))
        conn.execute("INSERT INTO ground_truth VALUES (?,?,?,?)",
                     (did, tcode, gt, f"qm={qm:.2f} qc={qc:.2f}"))
        for ev in evidence_rows:
            conn.execute(
                "INSERT INTO evidence (id, dispute_id, item, kind, source, title, data_json, verified, "
                "relevance, reliability, strength, band, acquired_at, ai_analysis_json) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (f"EVS-{uuid.uuid4().hex[:9]}", did, ev["item"], ev["kind"], ev["source"], ev["title"],
                 db.jdumps(ev.get("data", {})), ev.get("verified", 0), 1.0, ev.get("strength"),
                 None, None, _iso(filed), db.jdumps(ev.get("ai")) if ev.get("ai") else None))
        if i and i % 2000 == 0:
            conn.commit()
            print(f"  ...{i}/{n}")
    conn.commit()
    return n
