from app.engines import burden


def test_qd_burden_on_merchant():
    b = burden.for_category("QD")
    assert b["bearer"] == "Merchant"
    assert "undamaged" in b["obligation"]
    assert b["rule"] == "AMEX-4553-R2"


def test_nr_burden_delivery_proof():
    b = burden.for_category("NR")
    assert b["bearer"] == "Merchant"
    assert any("scan" in s.lower() or "signature" in s.lower() for s in b["satisfies_with"])


def test_every_category_has_burden():
    for cat in ("FR", "NR", "QD", "BA", "AR", "SP"):
        b = burden.for_category(cat)
        assert b["bearer"] and b["obligation"] and b["default_if_not_met"] and b["rule"]
