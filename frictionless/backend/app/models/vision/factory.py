"""Vision factory with INDEPENDENT per-stage fallback.

Stage A (product verification) and Stage B (damage assessment) are loaded and
reported independently, so a failure in one never disables the other:

    * CLIP fails      -> only Stage A falls back to MockVisionModel
    * BLIP VQA fails  -> only Stage B falls back to MockDamageAssessmentModel

This matters on constrained hardware (e.g. a 4 GB GPU): CLIP ViT-L/14 and the small
BLIP VQA Base (Salesforce/blip-vqa-base) both fit and run REAL, while the retired
BLIP-2 (OPT-2.7B) did not fit and was replaced.

Stage B is resolved in a preference order, best-grounded first:

    1. GroundedDamageAssessmentModel  - calibrated CLIP head for the score plus
       fine-tuned BLIP for the description. Requires `damage_head.joblib`.
    2. BLIPVQADamageAssessmentModel   - BLIP alone; grounded if a fine-tuned
       checkpoint exists, otherwise zero-shot. Reports which in provenance.
    3. MockDamageAssessmentModel      - deterministic DEMO inference.

Each step down is a real capability loss, so each is reported rather than
hidden: `vision_info()` carries the `grounding` block the UI badge reads.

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
        return MockVisionModel()


def _try_damage_model() -> DamageAssessmentModel:
    """Load the best available Stage B model; fall back to the mock on ANY error."""
    try:
        from .grounded_damage_model import GroundedDamageAssessmentModel

        return GroundedDamageAssessmentModel()
    except Exception:
        pass    # no calibrated head (or its deps) - try BLIP on its own
    try:
        from .blip_vqa_model import BLIPVQADamageAssessmentModel

        return BLIPVQADamageAssessmentModel()
    except Exception:
        return MockDamageAssessmentModel()


def _build() -> dict:
    global _state
    if _state is not None:
        return _state
    info = resolve_ai_mode()
    if info["effective_mode"] == "real":
        # Independent construction: a BLIP VQA failure must NOT disable CLIP.
        vision = _try_clip()
        damage = _try_damage_model()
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
    prov = d.provenance() if hasattr(d, "provenance") else dict(getattr(d, "PROVENANCE", {}))
    return {
        # Is Stage B actually grounded in real damage imagery? The UI must be
        # able to answer this without inferring it from a model name.
        "grounding": {
            "mode": prov.get("mode", "UNKNOWN"),
            "grounded": str(prov.get("mode", "")).startswith("GROUNDED"),
            "detail": prov,
        },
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
