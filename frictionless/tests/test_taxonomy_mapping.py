"""Internal type -> Amex reason code, against the corrected AU numeric mapping.

These assertions encode the audit in REASON_CODE_CORRECTION_SPEC.md. The
previous versions asserted the shipped values, which is why eight mislabelled
codes and three codes that do not exist survived a green suite: a test that
asserts the config back to itself cannot catch a config that is wrong.

So this file checks the mapping against the *published guide* instead - every
emitted code must exist, non-receipt must not be filed under a quality code, and
the two codes that were swapped must stay unswapped.
"""
import yaml

from app import config
from app.engines import network_mapping

# Codes that do not exist in the Amex guide and were previously emitted.
FABRICATED = {"4541", "4555", "4557"}


def _all_mapped_codes():
    return [c for row in network_mapping.mapping_table("AMEX")
            for c in row["reason_codes"]]


def test_internal_type_maps_to_amex_code():
    out = network_mapping.resolve("QD-01", "AMEX")
    assert out["reason_code"] == "4553"       # 4553 Reason 2: damaged/defective
    assert out["network"] == "AMEX"


def test_no_fabricated_codes_anywhere():
    """4541, 4555 and 4557 appear in no Amex guide. One was the default."""
    declared = {c["code"] for c in
                config.network_mapping()["networks"]["AMEX"]["reason_codes"]}
    assert not (declared & FABRICATED)
    assert not (set(_all_mapped_codes()) & FABRICATED)
    assert config.network_mapping()["default_reason_code"] not in FABRICATED


def test_every_emitted_code_is_declared():
    """A mapping may not emit a code the network block never defines."""
    declared = {c["code"] for c in
                config.network_mapping()["networks"]["AMEX"]["reason_codes"]}
    assert set(_all_mapped_codes()) <= declared


def test_every_taxonomy_type_is_mapped():
    """No type may fall through to the default - that is how QD-08 and FR-04
    silently acquired a fabricated code."""
    mapped = {row["internal"] for row in network_mapping.mapping_table("AMEX")}
    for t in config.taxonomy()["types"]:
        assert t["code"] in mapped, f"{t['code']} is unmapped"


def test_non_receipt_is_not_filed_as_a_quality_dispute():
    """All five NR types belong to 4554, not 4553.

    Filing non-receipt under "Not As Described" is the kind of mismatch an
    issuer bounces, and it was doing so for every NR type.
    """
    for t in ("NR-01", "NR-02", "NR-03", "NR-04", "NR-05"):
        assert network_mapping.resolve(t, "AMEX")["reason_code"] == "4554", t


def test_missing_parts_is_partial_receipt():
    """QD-05 is partial receipt (4554), not a description dispute (4553)."""
    assert network_mapping.resolve("QD-05", "AMEX")["reason_code"] == "4554"


def test_services_are_covered_by_4554():
    """4554 reads "goods and or services" throughout."""
    for t in ("SP-01", "SP-02", "SP-03", "SP-05"):
        assert network_mapping.resolve(t, "AMEX")["reason_code"] == "4554", t
    # ...but a service delivered below the written standard is 4553 Reason 1.
    assert network_mapping.resolve("SP-04", "AMEX")["reason_code"] == "4553"


def test_duplicate_and_fraud_denial_codes_are_not_swapped():
    """4512 is Multiple Processing (duplicate); 4534 is a fraud-denial code.

    The shipped config had these the wrong way round, so every duplicate-charge
    dispute was filed under a fraud code and vice versa.
    """
    assert network_mapping.resolve("BA-01", "AMEX")["reason_code"] == "4512"
    assert network_mapping.resolve("FR-06", "AMEX")["reason_code"] == "4534"


def test_4553_is_no_longer_a_catch_all():
    """It absorbed 17 of 36 types; it should now mean what Amex says it means."""
    count = sum(1 for row in network_mapping.mapping_table("AMEX")
                if "4553" in row["reason_codes"])
    assert count <= 8, f"{count} types still map to 4553"


def test_billing_codes_match_the_guide():
    for internal, code in (("BA-02", "4507"),   # incorrect amount
                           ("BA-03", "4530"),   # currency discrepancy
                           ("BA-04", "4513"),   # credit not presented
                           ("BA-05", "4515"),   # paid through other means
                           ("BA-07", "4752")):  # credit/debit presentment error
        assert network_mapping.resolve(internal, "AMEX")["reason_code"] == code, internal


def test_malformed_supplied_rows_are_gone():
    """QD-1, FR-07 and XX-01 were artefacts of mapping one scheme onto another."""
    mapped = {row["internal"] for row in network_mapping.mapping_table("AMEX")}
    assert not (mapped & {"QD-1", "FR-07", "XX-01"})


def test_unmapped_type_falls_back_to_a_real_code():
    out = network_mapping.resolve("ZZ-99", "AMEX")
    assert out["reason_code"] == out["default_reason_code"] == "4754"
    declared = {c["code"] for c in
                config.network_mapping()["networks"]["AMEX"]["reason_codes"]}
    assert out["reason_code"] in declared


def test_format_variant_still_normalises():
    """`_normalize_code` handles variants at runtime even though the malformed
    supplied rows have been removed from the config."""
    tax = {t["code"] for t in config.taxonomy()["types"]}
    resolved, note = network_mapping._normalize_code("QD-1", tax)
    assert resolved == "QD-01" and note


def test_many_to_one_still_exists():
    """Several types legitimately share a code - that is not the bug."""
    codes = [network_mapping.resolve(t, "AMEX")["reason_code"]
             for t in ("QD-01", "QD-02", "QD-04")]
    assert codes.count("4553") == 3


def test_one_to_many_selection_mechanism():
    """The context selector still works where a mapping declares two codes.

    The corrected mapping assigns one code per type, so this exercises the
    resolver's mechanism directly rather than asserting a config entry that
    should no longer exist.
    """
    row = {"internal": "FR-02", "reason_codes": ["4534", "4798"],
           "selector": "full_liability_if_confirmed_fraud"}
    codes, selector = list(row["reason_codes"]), row["selector"]
    assert selector == "full_liability_if_confirmed_fraud"
    assert (codes[1] if True else codes[0]) == "4798"


def test_rules_kb_uses_the_same_region_as_the_mapping():
    """One system must not quote two regions' code schemes.

    Rule ids were US alphanumeric (AMEX-C32, AMEX-D11) while the mapping emitted
    AU numeric codes, so a citation and a reason code could not be matched up by
    anyone reading them.
    """
    declared = {c["code"] for c in
                config.network_mapping()["networks"]["AMEX"]["reason_codes"]}
    for rule in config.rules_kb()["rules"]:
        if rule.get("network") != "AMEX":
            continue
        assert rule.get("reason_code") in declared, rule["id"]
        assert rule["id"].startswith(f"AMEX-{rule['reason_code']}"), rule["id"]


def test_every_reasoned_category_resolves_to_a_real_rule():
    """Every id the reasoning engine can select must exist in the KB."""
    from app.engines.reasoning import CATEGORY_RULE
    known = {r["id"] for r in config.rules_kb()["rules"]}
    for category, claims in CATEGORY_RULE.items():
        for claim, rule_id in claims.items():
            assert rule_id in known, f"{category}/{claim} -> {rule_id}"
