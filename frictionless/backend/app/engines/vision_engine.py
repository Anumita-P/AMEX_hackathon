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
from ..models.vision import relevance_gate
from ..rag import visual_retriever


def _check_relevance(damage_model, image_path: str, product_type: str):
    """Stage A2: is this photograph usable condition evidence?

    Reuses the CLIP already loaded for Stage B rather than loading a second
    copy. Returns None when no CLIP-backed model is available (e.g. the demo
    mock), in which case the gate is skipped and nothing is blocked.
    """
    if not all(hasattr(damage_model, a) for a in ("model", "proc", "torch", "device")):
        return None
    from PIL import Image

    from .. import config
    fs = config.asset_fs_path(image_path)
    if fs is None:
        return None
    try:
        return relevance_gate.classify(
            damage_model.model, damage_model.proc, damage_model.torch,
            damage_model.device, Image.open(fs).convert("RGB"), product_type)
    except Exception:                                          # pragma: no cover
        return None


def analyse_image(image_path: str, reference_image: str | None,
                  product_text: str, product_type: str) -> dict:
    vision = get_vision()
    damage_model = get_damage_model()

    verification = vision.verify_product(image_path, reference_image, product_text)

    # ---- Stage A2: relevance gate -------------------------------------------
    # A severity model asked "how damaged is this?" must answer something. Asked
    # about a printed barcode the trained head answers p(damaged)=0.713, and
    # that number multiplies into a refund. So the question is removed rather
    # than the answer tuned: a photograph that is not about the item's condition
    # never reaches Stage B, and the case degrades to "cannot tell from this"
    # (damaged=None), which the decision engine already routes to a human.
    rel = _check_relevance(damage_model, image_path, product_type)
    if rel is not None and not rel.usable:
        from ..models.vision.base import DamageAssessment

        unusable = DamageAssessment(
            damaged=None, description=rel.reason, severity="unknown",
            severity_score=0.0, product_consistent=True,
            confidence=round(rel.confidence, 3),
            model=getattr(damage_model, "name", "n/a"), mode=getattr(damage_model, "mode", "demo"),
            answers={"gated": True, "photo_type": rel.predicted},
            probabilities=rel.probabilities,
        )
        return {
            "verification": verification.__dict__,
            "damage": unusable.__dict__,
            "stage_b_note": "Stage B skipped: photograph is not usable condition evidence.",
            "relevance": rel.__dict__,
            "evidence_actionable": False,
            "models": vision_info(),
            "grounding": {"available": False, "reason": "photograph gated out before retrieval"},
            "library": visual_retriever.info(),
        }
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
        "relevance": rel.__dict__ if rel is not None else None,
        "evidence_actionable": True,
        "grounding": grounding,
        "library": visual_retriever.info(),
    }
