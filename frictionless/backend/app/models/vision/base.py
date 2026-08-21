"""VisionModel interfaces (image pipeline).

Stage A - Product Verification:  VisionModel          (CLIP ViT-L/14 in real mode)
Stage B - Damage Assessment:     DamageAssessmentModel (BLIP VQA Base in real mode)

Mock implementations return deterministic, precomputed inference for the
curated synthetic evidence and hash-derived values elsewhere, and are clearly
labelled DEMO INFERENCE in the UI.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ProductVerification:
    match: bool
    similarity: float                 # 0..1 combined similarity
    image_similarity: float
    text_similarity: float
    threshold: float = 0.70
    model: str = ""
    mode: str = "demo"
    reason: str = ""


@dataclass
class DamageAssessment:
    damaged: bool | None
    description: str
    severity: str                     # none | minor | moderate | severe
    severity_score: float             # 0..1
    product_consistent: bool
    confidence: float
    model: str = ""
    mode: str = "demo"
    answers: dict = field(default_factory=dict)
    # What actually backs this assessment: GROUNDED_VQA (fine-tuned on real
    # damage imagery), ZERO_SHOT (generic pretraining) or DEMO. The UI must
    # never claim grounding that did not happen, so this travels with the
    # result rather than being inferred from the model name.
    provenance: dict = field(default_factory=dict)


class VisionModel:
    name = "base"
    mode = "demo"

    def verify_product(self, image_path: str, reference_image: str | None,
                       product_text: str) -> ProductVerification:
        raise NotImplementedError


class DamageAssessmentModel:
    name = "base"
    mode = "demo"

    def assess(self, image_path: str, product_type: str) -> DamageAssessment:
        raise NotImplementedError
