"""Asking a party for evidence has to be actionable at the other end.

Before this existed an analyst pressing "request more evidence" set the case to
RESOLVED and told nobody what was wanted, so the request could not be answered.
"""
import pytest

from app.engines import deadlines, evidence_engine
from app.services import clocks, evidence_requests


DEMO_KEY = "rahul-damaged-laptop"          # QD-01, damaged laptop


@pytest.fixture()
def case(conn):
    """The curated QD-01 case's internal id (not its case number)."""
    from app import db
    row = db.q1(conn, "SELECT id FROM disputes WHERE demo_key=?", (DEMO_KEY,))
    assert row, "curated case missing from the test database"
    return row["id"]


def _dispute(conn, case_id):
    from app import db
    return db.q1(conn, "SELECT * FROM disputes WHERE id=?", (case_id,))


def test_vocabulary_is_not_empty_and_holds_real_items(conn):
    vocab = evidence_requests.vocabulary()
    assert "merchant_qc_record" in vocab
    assert "customer_damage_photo" in vocab
    assert len(vocab) > 20


def test_an_unknown_item_is_refused(conn, case):
    with pytest.raises(ValueError, match="unknown evidence item"):
        evidence_requests.open_request(
            conn, case, {"merchant": ["the QC thing"]}, by="analyst:test")


def test_a_request_naming_nothing_is_refused(conn, case):
    with pytest.raises(ValueError, match="at least one evidence item"):
        evidence_requests.open_request(
            conn, case, {"merchant": [], "card_member": []}, by="analyst:test")


def test_request_names_items_reopens_the_case_and_notifies(conn, case):
    from app import db

    out = evidence_requests.open_request(
        conn, case,
        {"merchant": ["merchant_qc_record"], "card_member": ["customer_damage_photo"]},
        by="analyst:test", note="the first upload was unreadable")

    assert set(out["parties"]) == {"merchant", "card_member"}
    assert out["parties"]["merchant"]["items"] == ["merchant_qc_record"]

    # the case is open for upload again, not resolved
    assert _dispute(conn, case)["status"] == "AWAITING_EVIDENCE"

    # both parties were told, by name, with the reviewer's note
    rows = db.q(conn, "SELECT * FROM notifications WHERE dispute_id=?", (case,))
    bodies = " ".join(r["body"] for r in rows)
    assert "merchant qc record" in bodies
    assert "customer damage photo" in bodies
    assert "unreadable" in bodies


def test_each_party_asked_gets_a_fresh_window(conn, case):
    evidence_requests.open_request(
        conn, case, {"merchant": ["merchant_qc_record"]}, by="analyst:test")
    d = _dispute(conn, case)

    rnd = clocks.latest_round(d, "merchant")
    assert rnd and rnd["items"] == ["merchant_qc_record"]
    # the window now runs from the ask, so there is time left on it
    assert deadlines.for_dispute(d, {})["merchant"]["seconds_left"] > 0
    assert deadlines.for_dispute(d, {})["merchant"]["expired"] is False


def test_a_second_request_restarts_that_party_only(conn, case):
    # The database is shared across tests in this module, so measure deltas
    # rather than absolute counts.
    start = _dispute(conn, case)
    n_before = len(clocks.rounds(start))
    cm_before = clocks.latest_round(start, "card_member")

    evidence_requests.open_request(
        conn, case, {"merchant": ["merchant_qc_record"]}, by="analyst:test")
    first = clocks.latest_round(_dispute(conn, case), "merchant")["at"]
    evidence_requests.open_request(
        conn, case, {"merchant": ["return_policy"]}, by="analyst:test")

    d = _dispute(conn, case)
    assert clocks.latest_round(d, "merchant")["items"] == ["return_policy"]
    assert clocks.latest_round(d, "merchant")["at"] >= first
    # every ask is kept, so the trail shows what was wanted and when
    assert len(clocks.rounds(d)) == n_before + 2
    # the card member was not asked, so their clock was not touched
    assert clocks.latest_round(d, "card_member") == cm_before


def test_a_requested_item_becomes_something_the_case_waits_on(conn, case):
    d = _dispute(conn, case)
    before = {r["item"] for r in evidence_engine.required_for_dispute(d)}
    assert "communication_history" not in before

    evidence_requests.open_request(
        conn, case, {"merchant": ["communication_history"]}, by="analyst:test")
    after = evidence_engine.required_for_dispute(_dispute(conn, case))
    names = {r["item"] for r in after}
    assert "communication_history" in names

    added = next(r for r in after if r["item"] == "communication_history")
    assert added["source"] == "merchant"
    # A requirement invented after filing must not lose the case by default.
    assert added["critical"] is False


def test_analyst_request_more_evidence_no_longer_resolves_the_case(conn, case):
    from app.services import actions
    actions.analyst_action(conn, case, "analyst.test",
                           "request_more_evidence", None, "need the QC record")
    d = _dispute(conn, case)
    assert d["decision_action"] == "REQUEST_MORE_EVIDENCE"
    assert d["status"] == "AWAITING_EVIDENCE"


def test_asking_again_for_a_supplied_item_makes_it_outstanding_again(conn, case):
    """The ordinary re-request: the first upload arrived but was unreadable."""
    from app import db
    from app.engines import evidence_engine

    rows = db.q(conn, "SELECT * FROM evidence WHERE dispute_id=?", (case,))
    for r in rows:
        r["data"] = db.jloads(r["data_json"])
        r["ai_analysis"] = db.jloads(r["ai_analysis_json"])
    supplied = {r["item"] for r in rows}
    item = "delivery_confirmation"
    assert item in supplied, "fixture should already carry this item"

    d = _dispute(conn, case)
    before = evidence_engine.collect(evidence_engine.required_for_dispute(d), rows)
    assert item not in [m["item"] for m in before["missing"]]

    evidence_requests.open_request(conn, case, {"merchant": [item]},
                                   by="analyst:test", note="too blurred to read")

    d = _dispute(conn, case)
    after = evidence_engine.collect(evidence_engine.required_for_dispute(d), rows)
    assert item in [m["item"] for m in after["missing"]], \
        "an item asked for again is owed again until something newer arrives"
