from app.engines import integrity, decision


CLEAN = {"prior_disputes_90d": 0, "merchant_dispute_rate_pct": 1.0, "txn_hour": 12,
         "device_known": True, "location_matches": True, "prior_cm_merchant_disputes": 0}


def test_clean_context_low_suspicion():
    out = integrity.run(CLEAN)
    assert out["suspicion_score"] <= 0.10
    assert out["flag"] is False
    assert out["advisory_only"] is True


def test_suspicious_context_flags_review():
    ctx = dict(CLEAN, txn_hour=2, device_known=False, location_matches=False,
               merchant_dispute_rate_pct=6.0)
    out = integrity.run(ctx)
    assert out["suspicion_score"] >= 0.50
    assert out["flag"] is True
    assert out["reasons"]


def test_integrity_can_never_deny():
    """A raised integrity flag may force escalation, NEVER a deny."""
    ctx = dict(CLEAN, txn_hour=2, device_known=False, location_matches=False,
               merchant_dispute_rate_pct=9.0)
    integ = integrity.run(ctx)
    assert integ["flag"]
    # strongly merchant-favouring evidence bundle
    bundle = [
        {"item": "delivery_scan", "kind": "structured", "source": "merchant",
         "verified": True, "strength": 0.9},
        {"item": "signature_proof", "kind": "structured", "source": "merchant",
         "verified": True, "strength": 0.9},
        {"item": "gps_metadata", "kind": "structured", "source": "merchant",
         "verified": True, "strength": 0.85, "data": {"near_registered_address": True}},
        {"item": "delivery_photo", "kind": "image", "source": "merchant",
         "verified": True, "strength": 0.8},
        {"item": "shipping_record", "kind": "document", "source": "merchant",
         "verified": True, "strength": 0.8},
        {"item": "customer_statement", "kind": "structured", "source": "card_member",
         "verified": True, "strength": 0.4, "data": {}},
    ]
    collection = {"completeness": 1.0, "weighted_completeness": 1.0, "missing": [],
                  "missing_critical": []}
    cls = {"confidence": 0.9}
    dec = decision.run("NR", bundle, collection, integ, cls,
                       {"claim": "non_receipt", "delivery_consistent": True})
    assert dec["action"] != "AUTO_DENY"
    assert dec["action"] != "REPRESENT"
    assert dec["action"] == "ESCALATE_TO_ANALYST"
    assert dec["integrity_override"]
