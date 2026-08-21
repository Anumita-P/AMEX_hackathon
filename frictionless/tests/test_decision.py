from app import config
from app.engines import decision


def test_action_bands_configurable_and_ordered():
    th = config.decision_config()["thresholds"]
    actions = [b["action"] for b in th]
    assert actions == ["AUTO_APPROVE", "REQUEST_MORE_EVIDENCE", "ESCALATE_TO_ANALYST",
                       "REPRESENT", "AUTO_DENY"]


def test_action_for_score_bands():
    th = config.decision_config()["thresholds"]
    assert decision.action_for_score(0.85, th) == "AUTO_APPROVE"
    assert decision.action_for_score(0.30, th) == "REQUEST_MORE_EVIDENCE"
    assert decision.action_for_score(0.05, th) == "ESCALATE_TO_ANALYST"
    assert decision.action_for_score(-0.45, th) == "REPRESENT"
    assert decision.action_for_score(-0.85, th) == "AUTO_DENY"


def test_category_weights_sum_to_one():
    for cat, weights in config.decision_config()["weights"].items():
        assert abs(sum(weights.values()) - 1.0) < 1e-9, cat


def test_damaged_goods_weights_match_design():
    w = config.decision_config()["weights"]["QD"]
    assert w["product_condition"] == 0.30
    assert w["merchant_documentation"] == 0.20
    assert w["delivery_proof"] == 0.10
    assert w["return_policy"] == 0.20
    assert w["customer_evidence"] == 0.20


def test_score_within_bounds():
    bundle = [{"item": "customer_statement", "kind": "structured", "source": "card_member",
               "verified": True, "strength": 0.4, "data": {"timely_filing": True}}]
    collection = {"completeness": 0.2, "weighted_completeness": 0.2, "missing": [], "missing_critical": []}
    integ = {"suspicion_score": 0.05, "flag": False}
    dec = decision.run("QD", bundle, collection, integ, {"confidence": 0.8},
                       {"claim": "damage", "merchant_doc_items": ["merchant_packaging_qc"]})
    assert -1.0 <= dec["score"] <= 1.0
    assert 0.0 <= dec["confidence"] <= 0.95
    assert dec["contributions"]


def test_duplicate_pattern_auto_approves_with_refund():
    bundle = [
        {"item": "transaction_records", "kind": "structured", "source": "network",
         "verified": True, "strength": 0.85, "data": {"duplicate_detected": True, "delta_seconds": 2}},
        {"item": "authorization_records", "kind": "structured", "source": "network",
         "verified": True, "strength": 0.85, "data": {"two_authorizations_one_order": True}},
        {"item": "order_records", "kind": "structured", "source": "merchant",
         "verified": True, "strength": 0.8, "data": {"single_order": True}},
        {"item": "customer_statement", "kind": "structured", "source": "card_member",
         "verified": True, "strength": 0.6, "data": {"statement_matches_records": True}},
    ]
    collection = {"completeness": 0.8, "weighted_completeness": 0.92, "missing": [], "missing_critical": []}
    dec = decision.run("BA", bundle, collection, {"suspicion_score": 0.05, "flag": False},
                       {"confidence": 0.9}, {"claim": "duplicate", "amount_at_risk": 4999,
                                             "partial_refund": 4999})
    assert dec["action"] == "AUTO_APPROVE"
    assert dec["refund_amount"] == 4999
