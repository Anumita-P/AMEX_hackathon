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


def test_alias_family_satisfies_requirement():
    """A requirement is met by any member of its alias family.

    Regression guard for a real failure: reclassifying Rahul's case WITHIN the
    QD category (QD-01 -> QD-04) swapped the required item name from
    `customer_damage_photo` to `customer_photo`. The evidence was physically
    present under the other name, but exact string matching reported it missing
    and critical, which blocked an auto-decision on a case scoring +0.55.
    """
    required = [{"item": "customer_photo", "kind": "image", "source": "card_member",
                 "critical": True}]
    repo = [{"item": "customer_damage_photo", "kind": "image", "source": "card_member"}]
    out = evidence_engine.collect(required, repo)
    assert out["missing_critical"] == []
    assert out["available_count"] == 1
    # the substitution must be visible, never silent
    assert out["available"][0]["satisfied_by"] == ["customer_damage_photo"]
    assert "same evidence family" in out["available"][0]["alias_note"]


def test_alias_families_do_not_over_match():
    """Conservative grouping: a generic photo must not satisfy label evidence."""
    required = [{"item": "packaging_label", "kind": "image", "source": "card_member",
                 "critical": True}]
    repo = [{"item": "customer_photo", "kind": "image", "source": "card_member"}]
    out = evidence_engine.collect(required, repo)
    assert out["missing_critical"] == ["packaging_label"]


def test_exact_match_still_reports_no_substitution():
    required = [{"item": "customer_photo", "kind": "image", "source": "card_member",
                 "critical": True}]
    repo = [{"item": "customer_photo", "kind": "image", "source": "card_member"}]
    out = evidence_engine.collect(required, repo)
    assert out["missing_critical"] == []
    assert "satisfied_by" not in out["available"][0]
