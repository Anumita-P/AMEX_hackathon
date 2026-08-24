"""A dispute is decided under the rules in force when it was filed.

Adding the CR family silently re-classified a curated case that had been
resolving correctly for months: `meera-refund-missing` moved BA-04 -> CR-01, and
CR-01 asked her for a document she was never going to hold. She auto-denied at
+0.445. The rule change was right; applying it backwards was not.

Networks publish new reason codes and new evidence requirements several times a
year, so this is the ordinary condition rather than a one-off hazard. A dispute
filed in March and re-opened in September must still be explainable under the
March rulebook, or the explanation given to the merchant at the time becomes a
claim the system can no longer reproduce.
"""
import pytest

from app import config
from app.engines import evidence_engine
from app.rules import effective as eff

CR = {"CR-01", "CR-02", "CR-03", "CR-04", "CR-05", "CR-06"}
BEFORE, AFTER = "2026-08-01", "2026-09-01"


def test_a_new_family_does_not_reach_back():
    before = set(eff.type_codes_as_of(BEFORE))
    after = set(eff.type_codes_as_of(AFTER))
    assert not (before & CR), "CR did not exist on 2026-08-01"
    assert CR <= after
    assert after - before == CR


def test_everything_else_is_unaffected_by_the_date():
    """Only entries explicitly stamped with a date commence on one."""
    before = set(eff.type_codes_as_of(BEFORE))
    assert len(before) == 36
    for family in ("QD", "NR", "BA", "FR", "AR", "SP"):
        assert any(c.startswith(family) for c in before), family


def test_requirements_added_later_are_not_applied_retroactively():
    """The exact shape of the meera failure: a critical item she could not have
    held, from a rule that did not exist when she filed."""
    old = {r["item"] for r in evidence_engine.required_for("CR-01", as_of=BEFORE)}
    new = {r["item"] for r in evidence_engine.required_for("CR-01", as_of=AFTER)}
    assert "return_shipment_proof" not in old
    assert "return_shipment_proof" in new
    # The always-required default still applies, so the list is never empty.
    assert "customer_statement" in old


def test_no_date_means_always_in_force():
    """Every rule written before this mechanism existed must behave as it did."""
    assert eff.in_force({"item": "customer_statement"}, BEFORE)
    assert eff.in_force({"item": "customer_statement"}, None)
    assert len(evidence_engine.required_for("QD-01", as_of=BEFORE)) == \
           len(evidence_engine.required_for("QD-01", as_of=AFTER))


def test_an_unknown_or_missing_date_falls_back_to_current_rules():
    """A dispute with no usable filing date is judged under what is in force -
    failing open to the current ruleset, never to an empty one."""
    assert set(eff.type_codes_as_of(None)) == set(eff.type_codes_as_of("2099-01-01"))
    assert eff.in_force({"effective_from": "2026-08-24"}, "not-a-date")


@pytest.mark.parametrize("stamp", ["2026-08-24", "2026-08-24T09:00:00Z"])
def test_dates_and_timestamps_both_parse(stamp):
    assert eff.in_force({"effective_from": "2026-08-24"}, stamp)


def test_the_ruleset_is_recorded_for_reproducibility():
    """A decision has to be reproducible, so the ruleset that produced it is
    part of the record - not just the outcome."""
    old = eff.ruleset_stamp(BEFORE)
    new = eff.ruleset_stamp(AFTER)
    assert old["types_in_force"] == 36 and new["types_in_force"] == 42
    assert "CR" not in old["families_in_force"]
    assert "CR" in new["families_in_force"]
    assert new["network_mapping_version"] == config.network_mapping().get("version")


def test_corrections_are_deliberately_not_pinned():
    """Only entries stamped with a date commence on one.

    When 4541 turned out not to exist, that was not a rule change - it was the
    config being wrong about what the rules had always said. Pinning a
    correction would preserve the mistake and call it provenance.
    """
    mapping = config.network_mapping()["mappings"]["AMEX"]
    assert not any("effective_from" in row for row in mapping), (
        "the reason-code corrections must apply to every case, not commence")
