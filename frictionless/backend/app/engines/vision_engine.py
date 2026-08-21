"""Image pipeline orchestration.

Stage A - Product verification (CLIP in real mode / deterministic DEMO):
  Does this photo show the actual product from the transaction?
Stage B - Damage assessment (BLIP-2 in real mode / deterministic DEMO):
  Only after Stage A, assess damage, severity and product consistency.

The two stages are separate by design (per the technical design): Stage A
catches irrelevant or misleading uploads before Stage B evaluates them.
"""
from __future__ import annotations

from ..models.vision.factory import get_vision, get_damage_model, vision_info
from ..rag import visual_retriever


def analyse_image(image_path: str, reference_image: str | None,
                  product_text: str, product_type: str) -> dict:
    vision = get_vision()
    damage_model = get_damage_model()

    verification = vision.verify_product(image_path, reference_image, product_text)
    stage_b = None
    stage_b_note = None
    if verification.match:
        d = damage_model.assess(image_path, product_type)
        stage_b = d.__dict__
    else:
        # Stage A flagged a mismatch; Stage B still runs to capture what the
        # image shows, but is marked supplementary.
        d = damage_model.assess(image_path, product_type)
        stage_b = d.__dict__
        stage_b_note = "Stage A flagged product mismatch; Stage B output is supplementary."

    # Reference-library neighbours: ADVISORY CONTEXT ONLY.
    # Severity above is decided by CLIP zero-shot classification. Nothing here
    # feeds scoring.strength_for_image or the decision engine - it exists so a
    # reviewer can see which labelled reference images this photo resembles and
    # judge the machine's reasoning, instead of being handed a bare number.
    # The library has no "intact product" class, so it can identify a damage
    # type but cannot recognise undamaged goods; letting it move the score would
    # invent damage on good evidence.
    grounding = {"available": False, "reason": "no embedding available"}
    embed = getattr(damage_model, "embed_image", None)
    if embed is not None:
        try:
            vec = embed(image_path)
            if vec is not None:
                grounding = visual_retriever.neighbours(vec)
        except Exception as exc:                              # pragma: no cover
            grounding = {"available": False, "reason": f"{type(exc).__name__}: {exc}"}

    return {
        "verification": verification.__dict__,
        "damage": stage_b,
        "stage_b_note": stage_b_note,
        "models": vision_info(),
        "grounding": grounding,
        "library": visual_retriever.info(),
    }
