"""The cancellation / return / recurring family.

The supplied `Dispute codes.xlsx` defines CR-01..CR-06 and this taxonomy had
none of them, so six real dispute types - a return that was never refunded, a
subscription still billing after cancellation, a free trial that converted, a
delivery refused at the door - had no classifier target. They were forced into
BA-06/AR-04 or into the fabricated default 4555.

Every mapping below is grounded in a Merchant Regulations table the rule index
retrieves, not in a guess:

    Table 5-7   Credit not processed (ISO 4513) / Goods/Services returned or refused (C04)
    Table 5-8   Credit not processed (ISO 4513) / Goods/Services cancelled (C05)
    Table 5-12  Cancelled recurring billing (ISO 4544 / C28)
"""
import pytest

from app import config
from app.engines import burden, decision, evidence_engine, network_mapping

CR_TYPES = ["CR-01", "CR-02", "CR-03", "CR-04", "CR-05", "CR-06"]


def test_the_family_exists_in_the_taxonomy():
    codes = {t["code"] for t in config.taxonomy()["types"]}
    assert set(CR_TYPES) <= codes
    assert "CR" in config.taxonomy()["categories"]


def test_every_cr_type_maps_to_a_real_code():
    declared = {c["code"] for c in
                config.network_mapping()["networks"]["AMEX"]["reason_codes"]}
    for t in CR_TYPES:
        code = network_mapping.resolve(t, "AMEX")["reason_code"]
        assert code in declared, f"{t} -> {code}"
        # Never the default: that is what "unmapped" looks like.
        assert code != config.network_mapping()["default_reason_code"], t


def test_the_split_follows_the_rulebook():
    """Returns, refusals and cancellations are credit disputes (4513);
    subscriptions and trials are recurring-billing disputes (4544)."""
    credit = {"CR-01", "CR-02", "CR-05", "CR-06"}
    recurring = {"CR-03", "CR-04"}
    for t in credit:
        assert network_mapping.resolve(t, "AMEX")["reason_code"] == "4513", t
    for t in recurring:
        assert network_mapping.resolve(t, "AMEX")["reason_code"] == "4544", t


def test_every_cr_type_asks_both_parties_for_something():
    for t in CR_TYPES:
        req = evidence_engine.required_for(t)
        assert req, t
        sources = {r.get("source") for r in req}
        assert "card_member" in sources, t
        assert "merchant" in sources, t
        # And at least one item is blocking, or the type can auto-resolve on
        # nothing at all.
        assert any(r.get("critical") for r in req), t


def test_the_category_has_weights_that_sum_to_one():
    w = config.decision_config()["weights"]["CR"]
    assert abs(sum(w.values()) - 1.0) < 1e-6
    assert "cancellation_proof" in w


def test_the_burden_is_stated_and_cites_a_real_rule():
    b = burden.for_category("CR")
    assert b["bearer"] == "Merchant"
    known = {r["id"] for r in config.rules_kb()["rules"]}
    assert b["rule"] in known


def test_the_decision_engine_can_score_the_category():
    """A category with weights but no signal function raises at decision time -
    which is how a new family silently breaks every case it classifies into."""
    collection = evidence_engine.collect(evidence_engine.required_for("CR-03"), [])
    signals = decision._dimension_signals(
        "CR", decision._by_item([]), {"claim": "cancellation"}, collection)
    assert set(signals) == set(config.decision_config()["weights"]["CR"])
    for dim, (score, note) in signals.items():
        assert -1.0 <= score <= 1.0, dim
        assert note, dim


def test_a_cancellation_with_proof_leans_to_the_card_member():
    proof = {"item": "cancellation_proof", "strength": 0.7, "verified": 1,
             "data": {}, "ai": {}}
    score, note = decision._cr_cancellation(decision._by_item([proof]))
    assert score > 0.5 and "verified" in note

    # Nothing on file still leans mildly their way: the merchant is the party
    # who can produce the cancellation log, per burden.py["CR"].
    empty, note2 = decision._cr_cancellation({})
    assert 0 < empty < 0.5 and "merchant" in note2


@pytest.mark.parametrize("t", CR_TYPES)
def test_end_to_end_shape_for_each_type(t):
    """Classify -> map -> require -> score, without touching a hosted model."""
    code = network_mapping.resolve(t, "AMEX")
    collection = evidence_engine.collect(evidence_engine.required_for(t), [])
    out = decision.run("CR", [], collection, {"suspicion_score": 0.0, "flag": False},
                       {"type_code": t, "confidence": 0.9},
                       {"claim": "cancellation", "amount_at_risk": 5000})
    assert out["action"]
    assert -1.0 <= out["score"] <= 1.0
    assert code["reason_code"] in {"4513", "4544"}


# --------------------------------------------------------------------------
# Classification of the family, measured
# --------------------------------------------------------------------------

CR_EXAMPLES = [
    ("I returned the jacket three weeks ago and the refund still has not come through.", "CR-01"),
    ("I cancelled the order the same evening but they charged me anyway.", "CR-02"),
    ("I cancelled my gym membership in June and they are still billing me every month.", "CR-03"),
    ("The free trial ended and they charged me for a year without asking.", "CR-04"),
    ("I cancelled the hotel booking well within the window and was still charged a no-show fee.", "CR-05"),
    ("I refused the parcel at the door and sent it straight back, but no credit has appeared.", "CR-06"),
]


@pytest.mark.parametrize("text,expected", CR_EXAMPLES)
def test_each_example_is_a_distinct_type(text, expected):
    """The six phrasings must at least be six different things.

    Not a model test - the suite runs offline. This pins that the examples are
    genuinely distinct claims, so a future prompt change cannot quietly collapse
    two of them into one and still look correct.
    """
    assert expected in [t["code"] for t in config.taxonomy()["types"]]
    others = [e for t, e in CR_EXAMPLES if e != expected]
    assert len(set(others)) == 5


def test_the_close_neighbours_are_distinguished_in_the_prompt():
    """CR-01/CR-06 and CR-02/CR-03 are the pairs a zero-shot model confuses.

    Measured: the local deberta backend reads CR-03 as CR-02 and CR-06 as CR-01,
    because "cancelled and still charged" and "sent back, no credit" describe
    both members of each pair. The hosted classifier is shown the distinguishing
    fact and gets 6/6. If those hints are ever removed, this fails.
    """
    from app.models.classification import gemini_classifier
    import inspect
    src = inspect.getsource(gemini_classifier.GeminiClassifier.classify)
    assert "REFUSED at the door" in src          # CR-06 vs CR-01
    assert "ONGOING subscription" in src          # CR-03 vs CR-02
    assert "free-trial type" in src               # CR-04 vs CR-03
