"""Vision factory with INDEPENDENT per-stage fallback.

Stage A (product verification) and Stage B (damage assessment) are loaded and
reported independently, so a failure in one never disables the other:

    * CLIP fails      -> only Stage A falls back to MockVisionModel
    * BLIP VQA fails  -> only Stage B falls back to MockDamageAssessmentModel

This matters on constrained hardware (e.g. a 4 GB GPU): CLIP ViT-L/14 and the small
BLIP VQA Base (Salesforce/blip-vqa-base) both fit and run REAL, while the retired
BLIP-2 (OPT-2.7B) did not fit and was replaced.

The *actual loaded model state* is the source of truth: ``vision_info()``
returns per-stage ``{model, mode}`` entries. Legacy flat fields are kept for
backward compatibility with existing consumers.
"""
from __future__ import annotations

from ...system_info import resolve_ai_mode
from .base import VisionModel, DamageAssessmentModel
from .mock import MockVisionModel, MockDamageAssessmentModel

_state: dict | None = None


def _try_clip() -> VisionModel:
    """Attempt to load the real CLIP adapter; fall back to the mock on ANY error."""
    try:
        from .clip_model import CLIPVisionModel

        return CLIPVisionModel()
    except Exception:
        if _strict():
            raise
        return MockVisionModel()


def _try_damage() -> DamageAssessmentModel:
    """Load the Stage B adapter, falling back to the mock on ANY error.

    Order matters. CLIP zero-shot is tried first because BLIP-VQA-base was
    measured to be anti-correlated with ground truth on damage assessment
    (P(damaged)=0.34 for a cracked screen, 0.97 for undamaged packaging), while
    CLIP zero-shot separates severe from not-severe cleanly on the same images.
    BLIP is retained as a second option so a CLIP failure does not disable
    Stage B entirely. See docs/RAG_GROUNDING.md and clip_damage_model.py.
    """
    # 1. Trained, calibrated head - measured 87.8% binary / 75.2% severity on 638
    #    held-out REAL photographs. Opt-in only: the weights are CC BY-NC-SA
    #    (non-commercial) because the training corpus includes MVTec AD.
    try:
        from .calibrated_damage_model import CalibratedDamageAssessmentModel

        return CalibratedDamageAssessmentModel()
    except Exception:
        pass
    # 2. Zero-shot prompting - no training data needed, no licence encumbrance,
    #    but its confidence is a prompt softmax, not a fitted probability.
    try:
        from .clip_damage_model import CLIPZeroShotDamageModel

        return CLIPZeroShotDamageModel()
    except Exception:
        pass
    try:
        from .blip_vqa_model import BLIPVQADamageAssessmentModel

        return BLIPVQADamageAssessmentModel()
    except Exception:
        if _strict():
            raise
        return MockDamageAssessmentModel()


def _strict() -> bool:
    from ... import config
    return config.AI_MODE == "strict"


def _build() -> dict:
    global _state
    if _state is not None:
        return _state
    info = resolve_ai_mode()
    if info["effective_mode"] == "real":
        # Independent construction: a BLIP VQA failure must NOT disable CLIP.
        vision = _try_clip()
        damage = _try_damage()
    else:
        vision, damage = MockVisionModel(), MockDamageAssessmentModel()
    _state = {"vision": vision, "damage": damage, "info": info}
    return _state


def get_vision() -> VisionModel:
    return _build()["vision"]


def get_damage_model() -> DamageAssessmentModel:
    return _build()["damage"]


def vision_info() -> dict:
    """Per-stage runtime model state (source of truth) + legacy flat fields."""
    st = _build()
    v, d = st["vision"], st["damage"]
    return {
        # Per-stage (preferred; honest source of truth)
        "product_verification": {"model": v.name, "checkpoint": getattr(v, "checkpoint", None), "mode": v.mode},
        "damage_assessment": {"model": d.name, "checkpoint": getattr(d, "checkpoint", None), "mode": d.mode},
        "stages": {
            "A": {"name": "Product Verification", "model": v.name, "checkpoint": getattr(v, "checkpoint", None), "mode": v.mode},
            "B": {"name": "Damage Assessment", "model": d.name, "checkpoint": getattr(d, "checkpoint", None), "mode": d.mode},
        },
        # Legacy flat fields (backward compatibility)
        "product_verification_model": v.name,
        "damage_assessment_model": d.name,
        "mode": v.mode,
    }


def reset_cache() -> None:
    """Clear the cached build (used by tests to force re-resolution)."""
    global _state
    _state = None
