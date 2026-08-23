"""What a missed deadline does to the outcome, and when each clock starts.

Three behaviours are pinned here because all three are easy to break silently:

* a window starts on the EVENT that starts it, not on filing;
* a party who supplies nothing acceptable in time loses on burden, in the
  direction their burden points;
* evidence that was READ AND REJECTED leaves its requirement outstanding, so a
  party cannot discharge a burden by uploading the wrong file repeatedly.
"""
import os

import pytest

from app.engines import deadline_outcome


def _party(*, complete, expired, started=True, outstanding=()):
    return {
        "complete": complete,
        "settled": complete or expired,
        "outstanding": [{"item": o, "label": o.replace("_", " ")} for o in outstanding],
        "deadline": {"expired": expired, "started": started},
    }


def _state(cm, merchant, may_assess=True):
    return {"parties": {"card_member": cm, "merchant": merchant},
            "may_assess": may_assess}


def test_card_member_missing_their_window_denies():
    """The claim is the card member's to substantiate. Unsupported, it fails."""
    state = _state(
        _party(complete=False, expired=True, outstanding=["customer_photo"]),
        _party(complete=True, expired=False))
    out = deadline_outcome.evaluate(state, 0.30)
    assert out["action"] == "AUTO_DENY"
    assert out["rule"] == "card_member_window_expired"
    # The reason has to name what was missing, or it is unactionable.
    assert "customer photo" in out["reason"]


def test_merchant_missing_their_window_approves():
    """Every category puts the burden on the merchant. Silence never discharges it."""
    state = _state(
        _party(complete=True, expired=False),
        _party(complete=False, expired=True, outstanding=["merchant_qc_record"]))
    out = deadline_outcome.evaluate(state, -0.10)
    assert out["action"] == "AUTO_APPROVE"
    assert out["rule"] == "merchant_window_expired"
    assert "merchant qc record" in out["reason"]


def test_merchant_failure_approves_even_on_a_negative_score():
    """A burden left undischarged outranks the balance of what did arrive.

    The merchant's own silence is why the score leans their way - there is no
    QC record to contradict the customer - so letting the score decide would
    reward not replying.
    """
    state = _state(
        _party(complete=True, expired=False),
        _party(complete=False, expired=True, outstanding=["merchant_qc_record"]))
    assert deadline_outcome.evaluate(state, -0.80)["action"] == "AUTO_APPROVE"


def test_both_silent_resolves_for_the_card_member():
    """When neither side answers, the burden decides - and it is the merchant's."""
    state = _state(
        _party(complete=False, expired=True, outstanding=["customer_photo"]),
        _party(complete=False, expired=True, outstanding=["merchant_qc_record"]))
    out = deadline_outcome.evaluate(state, 0.0)
    assert out["action"] == "AUTO_APPROVE"
    assert out["rule"] == "both_windows_expired"


def test_both_complete_and_balanced_escalates():
    """Two documented sides and no direction is a judgement, not more paperwork."""
    state = _state(_party(complete=True, expired=False),
                   _party(complete=True, expired=False))
    out = deadline_outcome.evaluate(state, 0.05)
    assert out["action"] == "ESCALATE_TO_ANALYST"
    assert out["rule"] == "both_complete_balanced"


def test_both_complete_and_decisive_is_left_alone():
    """A clear result is not overturned just because both sides replied."""
    state = _state(_party(complete=True, expired=False),
                   _party(complete=True, expired=False))
    assert deadline_outcome.evaluate(state, 0.62) is None


def test_open_window_never_overturns_a_scored_action():
    """The gate holds a collecting case; this must not second-guess the score.

    Regression: an earlier version returned REQUEST_MORE_EVIDENCE whenever a
    window was open, which fired on demo runs that resolve a case directly and
    turned a legitimate AUTO_APPROVE into a request for nothing in particular.
    """
    state = _state(
        _party(complete=False, expired=False, outstanding=["customer_photo"]),
        _party(complete=True, expired=False), may_assess=False)
    assert deadline_outcome.evaluate(state, 0.71) is None


def test_a_window_that_never_started_cannot_have_expired():
    """The merchant is not on the clock until there is something to answer."""
    state = _state(
        _party(complete=True, expired=False),
        _party(complete=False, expired=False, started=False,
               outstanding=["merchant_qc_record"]))
    # Not a merchant failure: they were never put on the clock.
    assert deadline_outcome.evaluate(state, 0.40) is None


# --------------------------------------------------------------------------
# Clock anchoring
# --------------------------------------------------------------------------

def test_windows_are_anchored_on_events_not_on_filing(conn):
    """Filing is not being asked, and being asked is when the clock starts."""
    from app import db
    from app.engines import deadlines
    from app.services import clocks

    row = db.q1(conn, "SELECT * FROM disputes WHERE demo_key='rahul-damaged-laptop'")
    dispute = dict(row)

    # No anchor yet: both windows fall back to the filing time.
    dispute["ctx_json"] = db.jdumps({})
    dl = deadlines.for_dispute(dispute, {})
    assert dl["card_member"]["starts_at"] == dl["filed_at"]
    # The merchant has nothing to answer, so their clock is not running.
    assert dl["merchant"]["started"] is False
    assert dl["merchant"]["expired"] is False

    # Once the request goes out, the card member's window runs from THAT moment.
    dispute["ctx_json"] = db.jdumps(
        {"clocks": {clocks.EVIDENCE_REQUESTED: "2026-08-20T10:00:00Z"}})
    dl = deadlines.for_dispute(dispute, {})
    assert dl["card_member"]["starts_at"] == "2026-08-20T10:00:00Z"

    # And the merchant's runs from the moment the card member finished.
    dispute["ctx_json"] = db.jdumps({"clocks": {
        clocks.EVIDENCE_REQUESTED: "2026-08-20T10:00:00Z",
        clocks.CARD_MEMBER_COMPLETE: "2026-08-20T11:00:00Z"}})
    dl = deadlines.for_dispute(dispute, {})
    assert dl["merchant"]["started"] is True
    assert dl["merchant"]["starts_at"] == "2026-08-20T11:00:00Z"


def test_an_anchor_is_stamped_once_and_never_restarted(conn):
    """A second upload must not hand a party a fresh window."""
    from app import db
    from app.services import clocks

    row = db.q1(conn, "SELECT id FROM disputes WHERE demo_key='rahul-damaged-laptop'")
    first = clocks.stamp(conn, row["id"], clocks.EVIDENCE_REQUESTED,
                         "2026-08-20T10:00:00Z")
    again = clocks.stamp(conn, row["id"], clocks.EVIDENCE_REQUESTED,
                         "2026-08-20T23:00:00Z")
    assert first == again == "2026-08-20T10:00:00Z"
    conn.rollback()


def test_demo_windows_are_opt_in_and_named(conn, monkeypatch):
    """Two-minute clocks must never be mistaken for the shipped policy."""
    from app import db
    from app.engines import deadlines

    dispute = dict(db.q1(conn, "SELECT * FROM disputes WHERE demo_key='rahul-damaged-laptop'"))

    monkeypatch.setenv("DEMO_DEADLINES", "0")
    shipped = deadlines.for_dispute(dispute, {})
    assert shipped["demo_windows"] is False
    assert shipped["card_member"]["window"] == "24 hours"

    monkeypatch.setenv("DEMO_DEADLINES", "1")
    monkeypatch.setenv("CARD_MEMBER_WINDOW_SECONDS", "120")
    monkeypatch.setenv("MERCHANT_WINDOW_SECONDS", "180")
    demo = deadlines.for_dispute(dispute, {})
    assert demo["demo_windows"] is True
    assert demo["card_member"]["window"] == "2 minutes"
    assert demo["merchant"]["window"] == "3 minutes"


# --------------------------------------------------------------------------
# Rejected evidence leaves the requirement outstanding
# --------------------------------------------------------------------------

def test_a_rejected_document_does_not_satisfy_its_requirement():
    """Presence by item name is not delivery.

    Regression for the reported failure: the gate reported "evidence complete
    on both sides" while the decision engine, which does read the rejection,
    scored the same case as "merchant documentation 1/2 provided" and asked for
    more evidence - naming nothing, because as far as the gate was concerned
    nothing was outstanding.
    """
    from app.engines import evidence_engine

    required = [{"item": "merchant_qc_record", "source": "merchant", "critical": True}]
    rejected_row = {
        "item": "merchant_qc_record",
        "ai_analysis": {"document": {"misfiled": {
            "problem": "wrong_document",
            "detail": "this file reads as a tax invoice, but it was submitted "
                      "as merchant qc record"}}},
    }
    out = evidence_engine.collect(required, [rejected_row])
    assert out["available_count"] == 0
    assert out["missing"][0]["item"] == "merchant_qc_record"
    # And it carries WHY, so the request can say what was wrong with it.
    assert out["missing"][0]["rejected"]["problem"] == "wrong_document"
    assert "tax invoice" in out["missing"][0]["rejected"]["detail"]


def test_an_accepted_document_still_satisfies_its_requirement():
    from app.engines import evidence_engine

    required = [{"item": "merchant_qc_record", "source": "merchant", "critical": True}]
    good = {"item": "merchant_qc_record",
            "ai_analysis": {"document": {"misfiled": None, "contradicted": None}}}
    out = evidence_engine.collect(required, [good])
    assert out["available_count"] == 1
    assert out["missing"] == []


def test_unanalysed_evidence_is_not_treated_as_rejected():
    """Absence of a verdict is not a verdict. A file awaiting analysis counts."""
    from app.engines import evidence_engine

    required = [{"item": "merchant_qc_record", "source": "merchant", "critical": True}]
    out = evidence_engine.collect(required, [{"item": "merchant_qc_record"}])
    assert out["available_count"] == 1
