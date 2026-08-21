from app.engines import classifier
from app import config


def test_damaged_goods_classifies_to_qd01():
    out = classifier.run("The laptop arrived with a cracked screen, it is damaged. I want a refund.")
    assert out["type_code"] == "QD-01"
    assert out["confidence"] >= config.decision_config()["classification_confidence_gate"]
    assert out["mode"] in ("demo", "real")


def test_duplicate_charge():
    out = classifier.run("I was charged twice - duplicate charge, billed two times for one order.")
    assert out["type_code"] == "BA-01"


def test_not_received():
    out = classifier.run("I never received my package, the item did not arrive.")
    assert out["type_code"] == "NR-01"


def test_unrecognized_transaction():
    out = classifier.run("I don't recognize this transaction, I never made this purchase.")
    assert out["type_code"] in ("FR-06", "FR-01")


def test_dropdown_mismatch_detected():
    # dropdown says 'not received' but the text describes damage
    out = classifier.run("The product arrived damaged and broken, the screen is cracked.",
                         dropdown="Item not received")
    assert out["type_code"].startswith("QD")
    assert out["dropdown_validated"] is False
    assert out["mismatch_note"]


def test_dropdown_match_validates():
    out = classifier.run("The product arrived damaged, cracked screen.", dropdown="Damaged / quality issue")
    assert out["dropdown_validated"] is True


def test_output_always_internal_taxonomy():
    out = classifier.run("service not provided, hotel booking never honoured")
    codes = {t["code"] for t in config.taxonomy()["types"]}
    assert out["type_code"] in codes
    assert not out["type_code"].isdigit()   # never a raw network reason code
