"""Per-stage vision fallback + honest reporting tests (BLIP VQA Base adapter).

Verifies the decoupled factory: a BLIP VQA failure must NOT disable CLIP, and the
reported per-stage modes/checkpoints must match the actually-loaded adapters.
All model construction is stubbed - no weights are downloaded in unit tests.

Stage B resolves in three tiers (grounded -> BLIP -> mock). The `clean` fixture
disables the grounded tier by default so each test controls exactly the tier it
is about; without that, a real `damage_head.joblib` on the developer's disk
would silently satisfy Stage B and every stub below would be ignored. The
grounded tier has its own tests at the bottom of this file.
"""
import pytest

from app.models.vision import factory

VQA_MOD = "app.models.vision.blip_vqa_model.BLIPVQADamageAssessmentModel"
GROUNDED_MOD = "app.models.vision.grounded_damage_model.GroundedDamageAssessmentModel"


class _OkClip:
    name = "CLIP ViT-L/14"
    checkpoint = "openai/clip-vit-large-patch14"
    mode = "real"

    def __init__(self):
        pass


class _OkVqa:
    name = "BLIP VQA Base"
    checkpoint = "Salesforce/blip-vqa-base"
    mode = "real"

    def __init__(self):
        pass


class _OkGrounded:
    name = "CLIP damage head + BLIP VQA (grounded)"
    checkpoint = "damage_head.joblib + blip-vqa-base"
    mode = "real"

    def __init__(self):
        pass

    def provenance(self):
        return {"mode": "GROUNDED_CALIBRATED", "model": self.name}


class _FailGrounded(_OkGrounded):
    def __init__(self):
        raise RuntimeError("no calibrated damage head")


class _FailClip(_OkClip):
    def __init__(self):
        raise RuntimeError("CLIP cannot load")


class _FailVqa(_OkVqa):
    def __init__(self):
        raise RuntimeError("BLIP VQA cannot load")


@pytest.fixture()
def clean(monkeypatch):
    factory.reset_cache()
    # Neutralise the grounded tier so these tests exercise the BLIP tier they
    # were written for, whether or not real artifacts exist on this machine.
    monkeypatch.setattr(GROUNDED_MOD, _FailGrounded)
    yield monkeypatch
    factory.reset_cache()


def _set_real(clean):
    clean.setattr(factory, "resolve_ai_mode", lambda: {"effective_mode": "real"})


def test_clip_real_vqa_fail_vqa_demo(clean):
    _set_real(clean)
    clean.setattr("app.models.vision.clip_model.CLIPVisionModel", _OkClip)
    clean.setattr(VQA_MOD, _FailVqa)
    info = factory.vision_info()
    assert factory.get_vision().mode == "real"
    assert factory.get_damage_model().mode == "demo"
    assert info["product_verification"]["mode"] == "real"
    assert info["damage_assessment"]["mode"] == "demo"


def test_clip_fail_vqa_real_clip_demo(clean):
    _set_real(clean)
    clean.setattr("app.models.vision.clip_model.CLIPVisionModel", _FailClip)
    clean.setattr(VQA_MOD, _OkVqa)
    info = factory.vision_info()
    assert info["product_verification"]["mode"] == "demo"
    assert info["damage_assessment"]["mode"] == "real"
    assert factory.get_vision().name == "MockVisionModel"
    assert factory.get_damage_model().name == "BLIP VQA Base"


def test_both_fail_both_demo(clean):
    _set_real(clean)
    clean.setattr("app.models.vision.clip_model.CLIPVisionModel", _FailClip)
    clean.setattr(VQA_MOD, _FailVqa)
    info = factory.vision_info()
    assert info["product_verification"]["mode"] == "demo"
    assert info["damage_assessment"]["mode"] == "demo"


def test_both_ok_both_real(clean):
    _set_real(clean)
    clean.setattr("app.models.vision.clip_model.CLIPVisionModel", _OkClip)
    clean.setattr(VQA_MOD, _OkVqa)
    info = factory.vision_info()
    assert info["product_verification"]["mode"] == "real"
    assert info["damage_assessment"]["mode"] == "real"


def test_demo_mode_both_demo(clean):
    clean.setattr(factory, "resolve_ai_mode", lambda: {"effective_mode": "demo"})
    info = factory.vision_info()
    assert info["product_verification"]["mode"] == "demo"
    assert info["damage_assessment"]["mode"] == "demo"
    assert factory.get_vision().name == "MockVisionModel"
    assert factory.get_damage_model().name == "MockDamageAssessmentModel"


def test_vqa_model_name_and_checkpoint_reported(clean):
    _set_real(clean)
    clean.setattr("app.models.vision.clip_model.CLIPVisionModel", _OkClip)
    clean.setattr(VQA_MOD, _OkVqa)
    info = factory.vision_info()
    assert info["damage_assessment"]["model"] == "BLIP VQA Base"
    assert info["damage_assessment"]["checkpoint"] == "Salesforce/blip-vqa-base"
    assert info["stages"]["B"]["checkpoint"] == "Salesforce/blip-vqa-base"
    assert info["product_verification"]["checkpoint"] == "openai/clip-vit-large-patch14"


def test_reporting_reflects_each_stage_and_legacy_fields(clean):
    _set_real(clean)
    clean.setattr("app.models.vision.clip_model.CLIPVisionModel", _OkClip)
    clean.setattr(VQA_MOD, _FailVqa)
    info = factory.vision_info()
    assert info["stages"]["A"]["mode"] == "real"
    assert info["stages"]["B"]["mode"] == "demo"
    assert info["stages"]["A"]["model"] == "CLIP ViT-L/14"
    # legacy flat fields kept for backward compat
    assert info["product_verification_model"] == "CLIP ViT-L/14"
    assert info["damage_assessment_model"] == "MockDamageAssessmentModel"
    assert "mode" in info


# --------------------------------------------------------------------------- #
# Stage B tier 1: the grounded adapter, when its artifacts are present
# --------------------------------------------------------------------------- #
def test_grounded_adapter_preferred_when_available(clean):
    """With a calibrated head present, Stage B uses it in preference to BLIP."""
    _set_real(clean)
    clean.setattr("app.models.vision.clip_model.CLIPVisionModel", _OkClip)
    clean.setattr(GROUNDED_MOD, _OkGrounded)
    clean.setattr(VQA_MOD, _OkVqa)

    info = factory.vision_info()
    assert factory.get_damage_model().name == _OkGrounded.name
    assert info["damage_assessment"]["mode"] == "real"
    assert info["grounding"]["mode"] == "GROUNDED_CALIBRATED"
    assert info["grounding"]["grounded"] is True


def test_grounded_failure_falls_back_to_blip_not_mock(clean):
    """Losing the calibrated head costs the score source, not the whole stage."""
    _set_real(clean)
    clean.setattr("app.models.vision.clip_model.CLIPVisionModel", _OkClip)
    clean.setattr(VQA_MOD, _OkVqa)          # grounded already fails via the fixture

    assert factory.get_damage_model().name == "BLIP VQA Base"
    assert factory.vision_info()["damage_assessment"]["mode"] == "real"


def test_demo_mode_never_reports_grounded(clean):
    """DEMO must never claim grounding, whatever artifacts exist on disk."""
    clean.setattr(factory, "resolve_ai_mode", lambda: {"effective_mode": "demo"})
    info = factory.vision_info()
    assert info["grounding"]["grounded"] is False
    assert info["grounding"]["mode"] == "DEMO"
