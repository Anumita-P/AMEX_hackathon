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


def _vlm_reading(image_path: str, product_text: str, product_type: str,
                 claim: str | None):
    """Stage A/B as answered by a vision-language model, or None.

    Kept alongside CLIP rather than replacing it. CLIP's head is calibrated on
    9,959 labelled images and reports measured frequencies; the VLM reports a
    judgement and can read a model number off a box, which CLIP structurally
    cannot. Neither subsumes the other, so both run and both are reported.
    """
    from ..models.vision import gemini_vision
    if not gemini_vision.available():
        return None
    from .. import config
    fs = config.asset_fs_path(image_path) or image_path
    try:
        out = gemini_vision.analyse(fs, product_text, product_type, claim)
    except Exception:                                          # pragma: no cover
        return None
    return out if out.ok else None


def _disagreement(vlm, damage: dict | None) -> dict | None:
    """Record where the two readers differ, without resolving it.

    Two independent readers disagreeing about whether goods are damaged is a
    fact about the evidence, not a tie to be broken by whichever ran last. It is
    surfaced so the analyst sees it, and so a case can be escalated on it.
    """
    if vlm is None or not damage:
        return None
    clip_damaged = damage.get("damaged")
    vlm_damaged = vlm.damaged_bool
    if clip_damaged is None or vlm_damaged is None:
        return None
    if clip_damaged == vlm_damaged:
        return None
    return {
        "field": "damaged",
        "trained_head": clip_damaged,
        "vision_model": vlm_damaged,
        "detail": (f"the trained damage head reads this photograph as "
                   f"{'damaged' if clip_damaged else 'undamaged'}, while "
                   f"{vlm.model} reads it as "
                   f"{'damaged' if vlm_damaged else 'undamaged'}"),
        "note": ("Two independent readers disagree; neither is overridden and "
                 "the case is a candidate for human review."),
    }



def _vlm_public(vlm) -> dict | None:
    """What the vision-language model saw, shaped for the API and the UI."""
    if vlm is None:
        return None
    return {
        "stage_a": {
            "identity_match": vlm.identity_match,
            "reason": vlm.identity_reason,
            "visible_product": vlm.visible_product,
            "read_brand": vlm.read_brand or None,
            "read_model": vlm.read_model or None,
        },
        "stage_b": {
            "usable_as_condition_evidence": vlm.usable,
            "damaged": vlm.damaged,
            "severity": vlm.severity,
            "damage_types": vlm.damage_types,
            "description": vlm.damage_description,
            "consistent_with_claim": vlm.consistent_with_claim,
            "consistency_reason": vlm.consistency_reason,
        },
        "confidence": vlm.confidence,
        "model": vlm.model,
        "mode": "real",
        "latency_ms": vlm.latency_ms,
    }


def analyse_image(image_path: str, reference_image: str | None,
                  product_text: str, product_type: str,
                  claim: str | None = None) -> dict:
    vision = get_vision()
    damage_model = get_damage_model()

    verification = vision.verify_product(image_path, reference_image, product_text)
    vlm = _vlm_reading(image_path, product_text, product_type, claim)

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
            "vlm": _vlm_public(vlm),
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
    # feeds scoring.strength_for_image or the decision engine - it exists so that
    # an analyst can see which labelled reference images this photo resembles and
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
        "vlm": _vlm_public(vlm),
        "disagreement": _disagreement(vlm, stage_b),
    }
