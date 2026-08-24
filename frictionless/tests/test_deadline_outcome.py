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


# --------------------------------------------------------------------------
# An unusable photograph is not delivered evidence
# --------------------------------------------------------------------------

def test_a_gated_photograph_does_not_satisfy_its_requirement():
    """Reported case: a printed label uploaded as the damage photograph.

    The relevance gate typed it "label" at 0.998, Stage B refused to assess it
    and the vision model independently returned usable=false - yet the card
    member counted as complete, so the deadline rule never saw a failure and the
    case escalated instead of asking for a usable photograph.
    """
    from app.engines import evidence_engine

    required = [{"item": "customer_photo", "source": "card_member", "critical": True}]
    row = {"item": "customer_photo", "ai_analysis": {
        "evidence_actionable": False,
        "relevance": {"usable": False, "predicted": "label", "confidence": 0.998},
    }}
    out = evidence_engine.collect(required, [row])
    assert out["available_count"] == 0
    rejected = out["missing"][0]["rejected"]
    assert rejected["problem"] == "unusable_photograph"
    assert "label" in rejected["detail"]


def test_a_photograph_of_the_wrong_product_does_not_count():
    from app.engines import evidence_engine

    required = [{"item": "customer_photo", "source": "card_member", "critical": True}]
    row = {"item": "customer_photo", "ai_analysis": {"vlm": {
        "model": "test-vlm",
        "stage_a": {"identity_match": "mismatch",
                    "reason": "the photo shows a smartphone, not the headphones purchased"},
        "stage_b": {"usable_as_condition_evidence": True},
    }}}
    out = evidence_engine.collect(required, [row])
    assert out["available_count"] == 0
    assert out["missing"][0]["rejected"]["problem"] == "wrong_product"


def test_cannot_tell_is_not_unusable():
    """A photograph the models cannot interpret is WEAK evidence, not rejected.

    Weak evidence is the scoring engine's business. Only an unambiguous verdict
    - the gate ruled it out, or the model said the condition cannot be judged -
    takes an item off the supplied list.
    """
    from app.engines import evidence_engine

    required = [{"item": "customer_photo", "source": "card_member", "critical": True}]
    row = {"item": "customer_photo", "ai_analysis": {
        "evidence_actionable": True,
        "vlm": {"stage_a": {"identity_match": "cannot_tell"},
                "stage_b": {"usable_as_condition_evidence": True,
                            "damaged": "cannot_tell"}},
    }}
    assert evidence_engine.collect(required, [row])["available_count"] == 1


def test_an_unusable_photo_is_not_credited_to_the_card_member():
    """Scoring blamed OUR missing reference data for THEIR unreadable photo.

    Both produced "cannot tell" and both paid +0.15. Only one of them is the
    system's own gap.
    """
    from app.engines import decision

    unusable = {"item": "customer_photo", "strength": 0.25, "ai": {
        "verification": {"category_consistent": None},
        "damage": {"damaged": None},
        "evidence_actionable": False,
        "relevance": {"predicted": "label"},
    }}
    signal, note = decision._qd_product_condition(
        decision._by_item([unusable]), {"claim": "damage"})
    assert signal == 0.0, f"unusable photo still scored {signal:+.2f} for the claimant"
    assert "does not show the item's condition" in note

    # Our own missing reference data still must not penalise the customer.
    no_reference = {"item": "customer_photo", "strength": 0.5, "ai": {
        "verification": {"category_consistent": None},
        "damage": {"damaged": None},
        "evidence_actionable": True,
    }}
    signal2, note2 = decision._qd_product_condition(
        decision._by_item([no_reference]), {"claim": "damage"})
    assert signal2 == 0.15 and "no reference image" in note2


def test_only_condition_evidence_is_judged_on_showing_condition():
    """A packaging photo is not a damage photo.

    Regression: the condition test was applied to every image, so the merchant's
    `merchant_packaging_photo` was rejected because "the laptop is shown with
    the lid closed, so the screen condition cannot be verified" - true, and
    irrelevant. It evidences packaging. Judging it by whether it shows damage
    marked valid merchant evidence as junk and flipped Rahul's curated case.
    """
    from app.engines import evidence_engine

    unusable_for_condition = {"vlm": {
        "model": "test-vlm",
        "stage_a": {"identity_match": "cannot_tell"},
        "stage_b": {"usable_as_condition_evidence": False,
                    "description": "the lid is closed"}}}

    # The card member's damage photo IS held to that standard...
    assert evidence_engine._image_rejection(
        unusable_for_condition, "customer_damage_photo") is not None
    # ...the merchant's packaging photo and the listing are not.
    for item in ("merchant_packaging_photo", "product_listing",
                 "delivery_photo", "merchant_qc_record"):
        assert evidence_engine._image_rejection(unusable_for_condition, item) is None, item


def test_the_wrong_product_is_rejected_in_any_slot():
    """Identity is not condition: a photo of a different product is wrong
    evidence wherever it was filed."""
    from app.engines import evidence_engine
    mismatch = {"vlm": {"model": "test-vlm",
                        "stage_a": {"identity_match": "mismatch",
                                    "reason": "shows a phone, not the desk purchased"},
                        "stage_b": {"usable_as_condition_evidence": True}}}
    for item in ("customer_damage_photo", "merchant_packaging_photo", "product_listing"):
        out = evidence_engine._image_rejection(mismatch, item)
        assert out and out["problem"] == "wrong_product", item


def test_a_blind_model_verdict_never_rejects_a_document_the_local_reader_read():
    """SVG cannot be rasterised. The model sees nothing and says so - that is a
    statement about the model, not about the document.

    Measured: doc_return_policy.svg extracted 734 characters locally and was
    refused as "does not contain any text or return policy details".
    """
    from app.ocr import gemini_reader
    assert not gemini_reader.can_see("doc_return_policy.svg")
    assert gemini_reader.can_see("photo.png")
    assert gemini_reader.can_see("scan.pdf")


def test_a_wrong_item_photo_is_proof_when_the_claim_is_a_wrong_item():
    """The mismatch is the case, not a defect in the evidence.

    Regression on the curated `sara-wrong-product`: ground truth CARD_MEMBER,
    score +0.768, auto-denied because both of her photographs were rejected as
    "wrong_product" - for showing the wrong product she was disputing.
    """
    from app.engines import evidence_engine

    shows_other_product = {
        "claim": "mismatch",
        "vlm": {"model": "test-vlm",
                "stage_a": {"identity_match": "mismatch",
                            "reason": "basic wired headphones, not the ANC model"},
                "stage_b": {"usable_as_condition_evidence": True}}}
    for item in ("customer_photo", "packaging_label", "product_listing"):
        assert evidence_engine._image_rejection(shows_other_product, item) is None, item

    # On a DAMAGE claim the same photograph is still wrong evidence.
    on_a_damage_claim = {**shows_other_product, "claim": "damage"}
    out = evidence_engine._image_rejection(on_a_damage_claim, "customer_photo")
    assert out and out["problem"] == "wrong_product"


# --------------------------------------------------------------------------
# A written statement is scored on what it says
# --------------------------------------------------------------------------

def test_a_refusal_scores_below_an_ordinary_statement():
    """Reported: every merchant response scored 0.74 and every card member
    statement 0.54, forever - so a detailed rebuttal carrying a QC reference and
    "I wont provide any evidence" contributed identical weight."""
    from app.engines import scoring

    def strength(mult):
        ev = {"item": "merchant_response", "kind": "structured", "verified": 1,
              "ai": {"statement": {"read": True, "multiplier": mult}}}
        return scoring.score_item(ev, 3)["strength"]

    refuses, ordinary, detailed = strength(0.65), strength(1.0), strength(1.127)
    assert refuses < ordinary < detailed
    assert ordinary == 0.74, "the shipped behaviour must remain the midpoint"


def test_an_unread_statement_is_unchanged():
    """No model, no change. The local path must score exactly as it did."""
    from app.engines import scoring
    ev = {"item": "merchant_response", "kind": "structured", "verified": 1}
    assert scoring.score_item(ev, 3)["strength"] == 0.74
    cm = {"item": "customer_statement", "kind": "structured", "verified": 1,
          "source": "card_member"}
    assert scoring.score_item(cm, 3)["strength"] == 0.54


def test_substance_maps_onto_the_multiplier_monotonically():
    from app.ai.statement_reader import StatementReading
    prev = None
    for sub in (0.0, 0.25, 0.5, 0.75, 1.0):
        m = StatementReading(True, substance=sub).multiplier
        if prev is not None:
            assert m > prev
        prev = m
    # A refusal is floored regardless of any substance the model reported.
    assert StatementReading(True, substance=0.9, refuses=True).multiplier < 1.0


def test_tone_is_explicitly_excluded_from_the_prompt():
    """A distressed, badly written account of a real problem must score well.

    Judging writing quality would penalise exactly the customers least able to
    argue for themselves, so the instruction says so in as many words.
    """
    from app.ai import statement_reader
    assert "never tone" in statement_reader.SYSTEM.lower() or \
           "not judge tone" in statement_reader.SYSTEM.lower()
    assert "least able to argue" in statement_reader.SYSTEM


def test_only_a_missing_ESSENTIAL_item_loses_by_default():
    """An optional gap must not cost a party the dispute.

    Regression on the curated `meera-refund-missing`: score +0.445, every
    essential item on file, auto-denied because one NON-critical courier receipt
    was outstanding - a document she had no reason to hold, on a complaint that
    an acknowledged refund never arrived.
    """
    optional_gap = {
        "complete": False, "settled": True,
        "outstanding": [{"item": "return_shipment_proof", "label": "return shipment proof"}],
        "critical_outstanding": [],
        "deadline": {"expired": True, "started": True},
    }
    fine = _party(complete=True, expired=False)
    assert deadline_outcome._failed(optional_gap) is False
    assert deadline_outcome.evaluate(_state(optional_gap, fine), 0.445) is None

    essential_gap = {**optional_gap, "critical_outstanding": ["customer_photo"]}
    assert deadline_outcome._failed(essential_gap) is True
    out = deadline_outcome.evaluate(_state(essential_gap, fine), 0.445)
    assert out["action"] == "AUTO_DENY"


def test_a_statement_that_answers_nothing_reads_WEAK():
    """Reported: "I wont provide any evidence" still scored 0.53 - MODERATE.

    Scaling alone was not enough. 0.60 base scaled to 0.39, then collected +0.05
    for being a verified record and +0.09 for corroboration, landing back over
    the 0.50 line. Those bonuses reward evidence that says something; a refusal
    earns neither. Applies symmetrically to both parties - a card member who
    writes something unrelated to their own complaint is in the same position.
    """
    from app.engines import scoring

    for item, source in (("merchant_response", "merchant"),
                         ("customer_statement", "card_member")):
        for st in ({"read": True, "multiplier": 0.65, "refuses_to_engage": True},
                   {"read": True, "multiplier": 0.65, "addresses_the_dispute": False}):
            out = scoring.score_item(
                {"item": item, "kind": "structured", "verified": 1,
                 "source": source, "ai": {"statement": st}}, 3)
            assert out["band"] == "WEAK", f"{item}/{st}: {out}"
            assert out["strength"] <= scoring.NIL_STATEMENT_CEILING

    # A statement that DOES engage is untouched by the cap.
    engaged = scoring.score_item(
        {"item": "merchant_response", "kind": "structured", "verified": 1,
         "ai": {"statement": {"read": True, "multiplier": 1.0,
                              "refuses_to_engage": False,
                              "addresses_the_dispute": True}}}, 3)
    assert engaged["strength"] == 0.74
