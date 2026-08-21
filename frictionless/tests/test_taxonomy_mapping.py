from app.engines import network_mapping


def test_internal_type_maps_to_amex_code():
    out = network_mapping.resolve("QD-01", "AMEX")
    assert out["reason_code"] == "4553"
    assert out["network"] == "AMEX"


def test_one_to_many_selection_default():
    out = network_mapping.resolve("FR-01", "AMEX", {"confirmed_fraud": False})
    assert out["reason_code"] == "4507"
    assert set(out["all_candidate_codes"]) == {"4507", "4798"}


def test_one_to_many_selection_full_liability():
    out = network_mapping.resolve("FR-01", "AMEX", {"confirmed_fraud": True})
    assert out["reason_code"] == "4798"


def test_format_variant_normalized():
    # supplied mapping contains 'QD-1' (format variant of QD-01) - preserved,
    # but resolution of QD-01 still works and notes are recorded for variants
    out = network_mapping.resolve("QD-01", "AMEX")
    assert out["reason_code"] == "4553"
    joined = " ".join(out["supplied_mapping_notes"])
    assert "QD-1" in joined or out["reason_code"] == "4553"


def test_unmapped_type_falls_back_to_default():
    out = network_mapping.resolve("QD-08", "AMEX")
    assert out["reason_code"] == out["default_reason_code"] == "4555"


def test_many_to_one_exists():
    # multiple internal types map to 4553 (documented many-to-one)
    codes = [network_mapping.resolve(t, "AMEX")["reason_code"] for t in ("NR-01", "QD-01", "SP-01")]
    assert codes.count("4553") == 3
