from app.engines import evidence_engine


def test_qd01_requires_six_items():
    req = evidence_engine.required_for("QD-01")
    items = {r["item"] for r in req}
    assert {"product_listing", "customer_damage_photo", "delivery_confirmation",
            "merchant_packaging_qc", "return_policy", "customer_statement"} == items


def test_collection_completeness():
    req = evidence_engine.required_for("QD-01")
    repo = [{"item": r["item"]} for r in req[:-1]]   # one missing
    col = evidence_engine.collect(req, repo)
    assert col["required_count"] == 6
    assert col["available_count"] == 5
    assert col["completeness_display"] == 83
    assert col["missing_count"] == 1


def test_missing_critical_tracked():
    req = evidence_engine.required_for("NR-01")
    repo = [{"item": "customer_statement"}]
    col = evidence_engine.collect(req, repo)
    assert "shipping_record" in col["missing_critical"]
