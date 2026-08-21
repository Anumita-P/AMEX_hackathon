"""Grounding provenance + RAG retrieval.

The theme of these tests is that BOTH features must be optional. The suite has
to pass on a machine with no FAISS index, no fine-tuned checkpoint and no
torch, and it must also pass once those exist. So the assertions are about
*honesty and invariants* - never claiming grounding that did not happen, never
letting an embedding decide which rule governs - rather than about a
particular artefact being present.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.app.engines import reasoning, scoring
from backend.app.models.vision import asset_paths
from backend.app.models.vision.factory import vision_info
from backend.app.models.vision.mock import MockDamageAssessmentModel
from backend.app.models.vision.vqa_questions import (SEVERITY_SCORE, Q_DAMAGED,
                                                     parse_severity)
from backend.app.rag import retriever as rag_retriever

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# grounding provenance - never claim grounding that did not happen
# --------------------------------------------------------------------------- #
def test_demo_model_never_reports_grounded():
    a = MockDamageAssessmentModel().assess("ev_laptop_damage.jpg", "laptop")
    assert a.provenance["mode"] == "DEMO"
    assert not scoring.is_grounded({"damage": a.__dict__})


def test_vision_info_exposes_grounding_block():
    info = vision_info()
    assert "grounding" in info
    assert isinstance(info["grounding"]["grounded"], bool)
    # grounded=True is only ever allowed alongside a GROUNDED_* mode
    if info["grounding"]["grounded"]:
        assert info["grounding"]["mode"].startswith("GROUNDED")


def test_scoring_uplift_applies_only_when_grounded():
    base_ai = {
        "verification": {"similarity": 0.82},
        "damage": {"damaged": True, "severity_score": 0.9, "confidence": 0.8},
    }
    ungrounded = scoring.strength_for_image(base_ai, "damage")

    grounded_ai = json.loads(json.dumps(base_ai))
    grounded_ai["damage"]["provenance"] = {"mode": "GROUNDED_VQA"}
    grounded = scoring.strength_for_image(grounded_ai, "damage")

    assert grounded >= ungrounded
    assert grounded - ungrounded <= scoring.GROUNDED_STRENGTH_UPLIFT + 1e-9
    # a zero-shot provenance must NOT earn the uplift
    zs = json.loads(json.dumps(base_ai))
    zs["damage"]["provenance"] = {"mode": "ZERO_SHOT"}
    assert scoring.strength_for_image(zs, "damage") == ungrounded


def test_grounding_uplift_cannot_alone_flip_weak_to_strong():
    """The uplift raises one item's strength; it must not manufacture a band jump
    from WEAK straight to STRONG."""
    weak = {"verification": {"similarity": 0.1},
            "damage": {"damaged": True, "severity_score": 0.3, "confidence": 0.4,
                       "provenance": {"mode": "GROUNDED_CALIBRATED"}}}
    assert scoring.band_for(scoring.strength_for_image(weak, "damage")) != "STRONG"


def test_severity_parsing_is_constrained_to_the_schema():
    assert parse_severity("the damage looks severe", True) == "severe"
    assert parse_severity("moderate", True) == "moderate"
    assert parse_severity("a bit scratched", True) == "moderate"   # unparseable -> middle
    assert parse_severity("severe", False) == "none"               # not damaged wins
    for label in set(SEVERITY_SCORE) - {"none"}:
        assert parse_severity(label, True) == label
    assert set(SEVERITY_SCORE) == {"none", "minor", "moderate", "severe"}


def test_training_and_inference_questions_come_from_one_module():
    """The guide flags drift between the dataset builder and the adapter as a
    hazard; both must import the same strings, not redefine them."""
    prep = (ROOT / "backend/app/models/vision/prepare_vqa_dataset.py").read_text()
    adapter = (ROOT / "backend/app/models/vision/blip_vqa_model.py").read_text()
    assert "from vqa_questions import" in prep
    assert "from .vqa_questions import" in adapter
    # neither file may hardcode its own copy of a question string
    assert Q_DAMAGED not in prep.replace("from vqa_questions import", "")
    assert Q_DAMAGED not in adapter


# --------------------------------------------------------------------------- #
# asset path resolution - the real adapters get filesystem paths
# --------------------------------------------------------------------------- #
def test_url_asset_path_resolves_to_a_real_file():
    resolved = asset_paths.resolve("/assets/evidence_images/ev_laptop_damage.jpg")
    assert resolved is not None and Path(resolved).exists()


def test_missing_asset_resolves_to_none_not_a_broken_path():
    assert asset_paths.resolve("/assets/evidence_images/does_not_exist.jpg") is None
    assert asset_paths.resolve(None) is None
    with pytest.raises(FileNotFoundError):
        asset_paths.require("/assets/evidence_images/does_not_exist.jpg")


# --------------------------------------------------------------------------- #
# RAG - optional, and never authoritative over configuration
# --------------------------------------------------------------------------- #
def test_retriever_reports_availability_without_raising():
    info = rag_retriever.get_retriever().info()
    assert isinstance(info["available"], bool)
    if not info["available"]:
        assert info["reason"]          # an unavailable retriever must say why


def test_explanation_works_with_or_without_retrieval():
    """The decision path must not depend on retrieval being present."""
    decision = {
        "action": "AUTO_APPROVE", "score": 0.62, "confidence": 0.81,
        "contributions": {
            "evidence_quality": {"weight": 0.4, "signal": 1, "contribution": 0.4,
                                 "note": "verified photo shows a severely cracked screen"},
            "merchant_response": {"weight": 0.3, "signal": -1, "contribution": -0.1,
                                  "note": "merchant provided no pre-shipment inspection"},
        },
    }
    burden = {"bearer": "merchant", "obligation": "show goods shipped undamaged.",
              "default_if_not_met": "resolve for the card member"}
    expl = reasoning.explain(decision, {"type_code": "QD-01"}, {"flag": False},
                             burden, {"missing": []}, "QD", {"claim": "damage"})

    assert expl["constrained"] is True
    assert expl["rule_citation"]["id"]            # deterministic citation always present
    assert "retrieval" in expl and isinstance(expl["cited_rules"], list)
    if expl["retrieval"]["available"]:
        # every retrieved rule is cited by id in the facts or listed separately
        for r in expl["cited_rules"]:
            assert r["rule_id"] and r["title"]
            assert r["rule_id"] != expl["rule_citation"]["id"]   # no duplicate of primary


@pytest.mark.skipif(not rag_retriever.available(), reason="rule index not built")
def test_hard_config_filter_beats_semantic_similarity():
    """A damage-worded query on a non-receipt dispute must not surface QD rules.
    This is the property that keeps embeddings out of the eligibility decision."""
    hits = rag_retriever.get_retriever().retrieve(
        "NR-01", "NR", "AMEX",
        ["cracked screen with severe fracture lines, damaged on arrival"], k=5)
    for h in hits:
        assert not h["rule_id"].startswith(("AMEX-C32", "AMEX-C33")), h


@pytest.mark.skipif(not rag_retriever.available(), reason="rule index not built")
def test_retrieved_rules_are_labelled_synthetic():
    """Nothing in the corpus may look like a real, citable Amex rulebook entry."""
    meta = json.loads((ROOT / "backend/app/rag/index/rules_meta.json").read_text())
    for doc in meta:
        if doc["kind"] == "network_rule":
            assert "[SYNTHETIC DEMO RULE" in doc["text"], doc["rule_id"]


@pytest.mark.skipif(not rag_retriever.available(), reason="rule index not built")
def test_type_scoped_documents_do_not_match_sibling_types():
    """A doc scoped to QD-06 must not surface on a QD-01 case just because both
    are QD. Otherwise a damaged-goods dispute cites 'counterfeit product'."""
    r = rag_retriever.get_retriever()
    hits = r.retrieve("QD-01", "QD", "AMEX",
                      ["verified photo shows a severely cracked screen"], k=8)
    for h in hits:
        doc = next(d for d in r.meta if d["rule_id"] == h["rule_id"])
        cats = doc["categories"]
        assert "*" in cats or "QD-01" in cats or "QD" in cats, (h["rule_id"], cats)
