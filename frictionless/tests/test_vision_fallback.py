"""Per-stage vision fallback + honest reporting tests.

Verifies the decoupled factory: a Stage B failure must NOT disable Stage A, and
the reported per-stage modes/checkpoints must match the actually-loaded
adapters. All model construction is stubbed - no weights are downloaded here.

Stage B has a three-deep real chain (see models/vision/factory._try_damage):

    CalibratedDamageAssessmentModel   trained head, measured 90.5% binary
      -> CLIPZeroShotDamageModel      no training data, no licence encumbrance
      -> BLIPVQADamageAssessmentModel kept so one failure cannot disable the stage
      -> Mock

CLIP zero-shot is preferred because BLIP-VQA-base was measured to be
anti-correlated with ground truth on damage assessment; BLIP is retained so a
CLIP failure does not disable the stage. Tests that need Stage B to fall back
to DEMO must therefore fail BOTH real adapters.
"""
import pytest

from app.models.vision import factory

VQA_MOD = "app.models.vision.blip_vqa_model.BLIPVQADamageAssessmentModel"
DMG_MOD = "app.models.vision.clip_damage_model.CLIPZeroShotDamageModel"
CAL_MOD = "app.models.vision.calibrated_damage_model.CalibratedDamageAssessmentModel"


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


class _FailClip(_OkClip):
    def __init__(self):
        raise RuntimeError("CLIP cannot load")


class _OkCalibrated:
    name = "CLIP damage head (retrained, commercially clean)"
    checkpoint = "damage_head_clean.joblib"
    mode = "real"

    def __init__(self):
        pass


class _FailCalibrated(_OkCalibrated):
    def __init__(self):
        raise RuntimeError("no calibrated head artefact")


class _OkDamage:
    name = "CLIP ViT-L/14 (zero-shot damage)"
    checkpoint = "openai/clip-vit-large-patch14"
    mode = "real"

    def __init__(self):
        pass


class _FailVqa(_OkVqa):
    def __init__(self):
        raise RuntimeError("BLIP VQA cannot load")


class _FailDamage(_OkDamage):
    def __init__(self):
        raise RuntimeError("CLIP zero-shot damage cannot load")


@pytest.fixture()
def clean(monkeypatch):
    factory.reset_cache()
    yield monkeypatch
    factory.reset_cache()


def _set_real(clean):
    clean.setattr(factory, "resolve_ai_mode", lambda: {"effective_mode": "real"})


def _stage_b(clean, primary_ok: bool, fallback_ok: bool, calibrated_ok: bool = False):
    """Stub every Stage B candidate so the chain under test is explicit.

    `calibrated_ok` defaults to False: the trained head is a build artefact that
    exists on a developer machine and not in CI, so these tests must not depend
    on whether it happens to be present.
    """
    clean.setattr(CAL_MOD, _OkCalibrated if calibrated_ok else _FailCalibrated)
    clean.setattr(DMG_MOD, _OkDamage if primary_ok else _FailDamage)
    clean.setattr(VQA_MOD, _OkVqa if fallback_ok else _FailVqa)


def test_stage_a_real_stage_b_all_fail_stage_b_demo(clean):
    """Stage A must survive a total Stage B failure."""
    _set_real(clean)
    clean.setattr("app.models.vision.clip_model.CLIPVisionModel", _OkClip)
    _stage_b(clean, primary_ok=False, fallback_ok=False)
    info = factory.vision_info()
    assert factory.get_vision().mode == "real"
    assert factory.get_damage_model().mode == "demo"
    assert info["product_verification"]["mode"] == "real"
    assert info["damage_assessment"]["mode"] == "demo"


def test_stage_a_fail_stage_b_real_stage_a_demo(clean):
    """A Stage A failure must not disable Stage B."""
    _set_real(clean)
    clean.setattr("app.models.vision.clip_model.CLIPVisionModel", _FailClip)
    _stage_b(clean, primary_ok=True, fallback_ok=True)
    info = factory.vision_info()
    assert info["product_verification"]["mode"] == "demo"
    assert info["damage_assessment"]["mode"] == "real"
    assert factory.get_vision().name == "MockVisionModel"
    assert factory.get_damage_model().name == "CLIP ViT-L/14 (zero-shot damage)"


def test_stage_b_primary_fails_falls_through_to_blip(clean):
    """CLIP zero-shot failing must fall through to BLIP, not straight to mock."""
    _set_real(clean)
    clean.setattr("app.models.vision.clip_model.CLIPVisionModel", _OkClip)
    _stage_b(clean, primary_ok=False, fallback_ok=True)
    info = factory.vision_info()
    assert info["damage_assessment"]["mode"] == "real"
    assert factory.get_damage_model().name == "BLIP VQA Base"


def test_both_fail_both_demo(clean):
    _set_real(clean)
    clean.setattr("app.models.vision.clip_model.CLIPVisionModel", _FailClip)
    _stage_b(clean, primary_ok=False, fallback_ok=False)
    info = factory.vision_info()
    assert info["product_verification"]["mode"] == "demo"
    assert info["damage_assessment"]["mode"] == "demo"


def test_both_ok_both_real(clean):
    _set_real(clean)
    clean.setattr("app.models.vision.clip_model.CLIPVisionModel", _OkClip)
    _stage_b(clean, primary_ok=True, fallback_ok=True)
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


def test_stage_b_model_name_and_checkpoint_reported(clean):
    _set_real(clean)
    clean.setattr("app.models.vision.clip_model.CLIPVisionModel", _OkClip)
    _stage_b(clean, primary_ok=True, fallback_ok=True)
    info = factory.vision_info()
    assert info["damage_assessment"]["model"] == "CLIP ViT-L/14 (zero-shot damage)"
    assert info["damage_assessment"]["checkpoint"] == "openai/clip-vit-large-patch14"
    assert info["stages"]["B"]["checkpoint"] == "openai/clip-vit-large-patch14"
    assert info["product_verification"]["checkpoint"] == "openai/clip-vit-large-patch14"


def test_blip_checkpoint_reported_when_it_is_the_loaded_adapter(clean):
    _set_real(clean)
    clean.setattr("app.models.vision.clip_model.CLIPVisionModel", _OkClip)
    _stage_b(clean, primary_ok=False, fallback_ok=True)
    info = factory.vision_info()
    assert info["damage_assessment"]["checkpoint"] == "Salesforce/blip-vqa-base"


def test_reporting_reflects_each_stage_and_legacy_fields(clean):
    _set_real(clean)
    clean.setattr("app.models.vision.clip_model.CLIPVisionModel", _OkClip)
    _stage_b(clean, primary_ok=False, fallback_ok=False)
    info = factory.vision_info()
    assert info["stages"]["A"]["mode"] == "real"
    assert info["stages"]["B"]["mode"] == "demo"
    assert info["stages"]["A"]["model"] == "CLIP ViT-L/14"
    # legacy flat fields kept for backward compat
    assert info["product_verification_model"] == "CLIP ViT-L/14"
    assert info["damage_assessment_model"] == "MockDamageAssessmentModel"
    assert "mode" in info


def test_calibrated_head_is_preferred_when_present(clean):
    """The trained head outranks zero-shot: 90.5% vs an unmeasured prompt set."""
    _set_real(clean)
    clean.setattr("app.models.vision.clip_model.CLIPVisionModel", _OkClip)
    _stage_b(clean, primary_ok=True, fallback_ok=True, calibrated_ok=True)
    assert factory.get_damage_model().name.startswith("CLIP damage head")


def test_missing_calibrated_head_falls_through_to_zero_shot(clean):
    """A machine without the artefact must still get a working Stage B."""
    _set_real(clean)
    clean.setattr("app.models.vision.clip_model.CLIPVisionModel", _OkClip)
    _stage_b(clean, primary_ok=True, fallback_ok=True, calibrated_ok=False)
    info = factory.vision_info()
    assert info["damage_assessment"]["mode"] == "real"
    assert factory.get_damage_model().name == "CLIP ViT-L/14 (zero-shot damage)"
