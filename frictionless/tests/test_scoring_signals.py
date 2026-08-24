"""Two signals that were computed and then thrown away now move the score."""
from app.engines import scoring


def test_read_confidence_discounts_a_poorly_read_document():
    clean = {"item": "merchant_qc_record", "kind": "document", "source": "merchant",
             "ai": {"document": {"available": True, "extraction_confidence": 0.98}}}
    smeared = {"item": "merchant_qc_record", "kind": "document", "source": "merchant",
               "ai": {"document": {"available": True, "extraction_confidence": 0.56}}}
    assert scoring.score_item(clean)["strength"] > scoring.score_item(smeared)["strength"]


def test_a_clean_read_is_not_promoted_above_the_ordinary_reliability():
    plain = {"item": "merchant_qc_record", "kind": "document", "source": "merchant"}
    clean = {"item": "merchant_qc_record", "kind": "document", "source": "merchant",
             "ai": {"document": {"available": True, "extraction_confidence": 1.0}}}
    assert scoring.score_item(clean)["strength"] <= scoring.score_item(plain)["strength"]


def test_confidence_factor_is_bounded():
    assert scoring.document_confidence_factor(1.0) == 1.0
    assert scoring.document_confidence_factor(0.0) == scoring.DOC_CONFIDENCE_FLOOR
    assert scoring.document_confidence_factor(None) == 1.0


def _photo(vlm_severity=None, disagree=False, usable=True):
    ai = {"verification": {"similarity": 0.8, "match": True},
          "damage": {"damaged": True, "severity": "moderate",
                     "severity_score": 0.66, "confidence": 0.80}}
    if vlm_severity:
        ai["vlm"] = {"confidence": 0.9,
                     "stage_b": {"damaged": "yes", "severity": vlm_severity,
                                 "usable_as_condition_evidence": usable}}
    if disagree:
        ai["disagreement"] = {"damage_head": True, "vision_model": False}
    return ai


def test_the_vision_model_severity_moves_the_number():
    head_only = scoring.strength_for_image(_photo())
    agreeing_severe = scoring.strength_for_image(_photo("severe"))
    agreeing_minor = scoring.strength_for_image(_photo("minor"))
    assert agreeing_severe > head_only > agreeing_minor


def test_a_gated_out_photo_contributes_nothing_however_confident():
    assert scoring.strength_for_image(_photo("severe", usable=False)) == \
           scoring.strength_for_image(_photo())


def test_disagreement_pulls_the_item_down_rather_than_picking_a_winner():
    agree = scoring.strength_for_image(_photo("moderate"))
    disagree = scoring.strength_for_image(_photo("moderate", disagree=True))
    assert disagree < agree
