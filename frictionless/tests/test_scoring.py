from app.engines import scoring


def test_signed_delivery_is_strong_090():
    s = scoring.score_item({"item": "signature_proof", "kind": "structured",
                            "source": "merchant", "verified": True})
    assert s["strength"] == 0.90
    assert s["band"] == "STRONG"


def test_merchant_email_moderate_060():
    s = scoring.score_item({"item": "merchant_email", "kind": "document",
                            "source": "merchant", "verified": False})
    assert s["strength"] == 0.60
    assert s["band"] == "MODERATE"


def test_screenshot_weak_035():
    s = scoring.score_item({"item": "screenshot", "kind": "image",
                            "source": "card_member", "verified": False})
    assert s["strength"] == 0.35
    assert s["band"] == "WEAK"


def test_verified_image_drives_strength_from_ai():
    ev = {"item": "customer_damage_photo", "kind": "image", "source": "card_member",
          "verified": True, "claim": "damage",
          "ai": {"verification": {"similarity": 0.82, "match": True},
                 "damage": {"damaged": True, "severity_score": 0.9, "confidence": 0.86}}}
    s = scoring.score_item(ev)
    assert abs(s["strength"] - 0.78) < 0.02
    assert s["band"] == "STRONG"


def test_scoring_deterministic():
    ev = {"item": "delivery_scan", "kind": "structured", "source": "merchant", "verified": True}
    assert scoring.score_item(ev) == scoring.score_item(ev)
