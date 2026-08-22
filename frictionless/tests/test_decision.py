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


def test_every_weighted_dimension_is_actually_computed():
    """The weight table and the engine must name the same dimensions.

    They did not. `weights.AR` carried `network_records: 0.15` for a dimension
    the AR branch never produced, so run() substituted a 0.0 signal and fifteen
    percent of every authorisation decision was a constant zero — while
    `device_location_context`, which the branch DID compute, had no weight and
    was silently discarded. Neither shows up as an error: the score just quietly
    means something other than what the config says it means.
    """
    from app import config
    from app.engines import decision

    cfg = config.decision_config()
    problems = []
    for category, weights in cfg["weights"].items():
        produced = set(decision._dimension_signals(category, {}, {"claim": "damage"}))
        configured = set(weights)
        dead = configured - produced
        orphan = produced - configured
        if dead:
            lost = sum(weights[d] for d in dead)
            problems.append(f"{category}: weighted but never computed {sorted(dead)} "
                            f"({lost:.2f} of the weight mass is a constant zero)")
        if orphan:
            problems.append(f"{category}: computed but never weighted {sorted(orphan)} "
                            f"(signal discarded)")
    assert not problems, "\n".join(problems)


def test_weights_sum_to_one_per_category():
    """A category whose weights do not sum to 1.0 cannot produce a score on the
    documented -1..+1 scale, so the thresholds stop meaning what they say."""
    from app import config

    cfg = config.decision_config()
    for category, weights in cfg["weights"].items():
        total = sum(weights.values())
        assert abs(total - 1.0) < 1e-9, f"{category} weights sum to {total}, not 1.0"
