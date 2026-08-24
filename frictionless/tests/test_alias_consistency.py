"""The gate and the scorer must read the same evidence.

`evidence_rules.yaml` declares alias families: `merchant_qc_record` and
`merchant_packaging_qc` are the same document filed under two names.
`evidence_engine.collect` has always resolved them. `decision._by_item` did not,
so a merchant who uploaded a QC record was told by the gate that everything had
been received and simultaneously scored as having produced nothing - "merchant
provided none of the 1 required document(s) - burden of proof not discharged".

Both halves are pinned here because the failure is silent: nothing errors, the
case simply resolves against the party who did what was asked.
"""
import pytest

from app.engines import decision, evidence_engine


def _family_pair():
    """A declared alias pair, or skip - the invariant is about real config."""
    families = evidence_engine.config.evidence_rules().get("item_alias_families") or []
    for fam in families:
        if len(fam) >= 2:
            return fam[0], fam[1]
    pytest.skip("no alias families declared in evidence_rules.yaml")


def test_by_item_resolves_alias_families():
    required_name, filed_name = _family_pair()
    bundle = [{"item": filed_name, "strength": 0.7, "source": "merchant"}]
    indexed = decision._by_item(bundle)

    assert indexed[filed_name], "the name it was filed under must resolve"
    assert indexed[required_name], (
        f"{required_name!r} must resolve to the file sent as {filed_name!r}; "
        "otherwise the scorer cannot see what the gate accepted")
    # Same row, not a copy, so `_best` still picks one item.
    assert indexed[required_name][0] is bundle[0]


def test_gate_and_scorer_agree_on_an_aliased_document():
    """The end the bug was actually reported at: complete, yet 'none provided'."""
    required_name, filed_name = _family_pair()
    required = [{"item": required_name, "source": "merchant", "critical": True}]
    row = {"item": filed_name, "strength": 0.7, "source": "merchant",
           "ai": {"document": {"misfiled": None, "contradicted": None}}}

    collected = evidence_engine.collect(required, [row])
    assert collected["missing"] == [], "the gate accepts the aliased document"

    items = decision._by_item([row])
    signal, note = decision._qd_merchant_docs(items, [required_name])
    assert "provided none" not in note, (
        f"the scorer contradicts the gate: {note}")
    # Burden discharged leans toward the merchant, i.e. not strongly positive.
    assert signal < 0.8


def test_an_unaliased_item_is_unaffected():
    bundle = [{"item": "customer_statement", "strength": 0.5}]
    indexed = decision._by_item(bundle)
    assert list(indexed) == ["customer_statement"]


def test_one_file_cannot_discharge_two_requirements():
    """Alias resolution must not let a single upload answer a two-item burden.

    Regression, and the reason alias resolution needed care rather than a
    blanket index: Rahul's curated case asks the merchant for BOTH a QC record
    and a packaging photograph, and those names are in the same alias family.
    Once aliases resolved, the one packaging photograph he did send matched both
    names and scored 2/2 - a merchant who produced one of the two things asked
    was recorded as having produced everything, and the curated ground truth
    ("Merchant cannot show pre-shipment QC") silently flipped.
    """
    photo = {"item": "merchant_packaging_photo", "strength": 0.7,
             "source": "merchant", "ai": {"document": {}}}
    items = decision._by_item([photo])

    # Both names resolve to it - that part is intended.
    assert items["merchant_packaging_photo"] and items["merchant_packaging_qc"]

    signal, note = decision._qd_merchant_docs(
        items, ["merchant_packaging_qc", "merchant_packaging_photo"])
    # One of two supplied, so the burden is half discharged and still leans
    # toward the card member - not fully discharged off a single file.
    assert "1/2" in note or "none" in note, note
    assert signal > 0.0, (
        f"one file answered a two-item burden: signal {signal}, note {note}")
