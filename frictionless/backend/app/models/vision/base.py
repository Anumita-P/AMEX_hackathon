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
    """Stage A output.

    ``match`` is retained for backward compatibility and now carries the claim
    the evidence actually supports: **category consistency** -- the photo shows
    an object of the transacted product's kind.

    ``instance_verified`` is the stronger claim (this is *that specific* unit /
    model / SKU). It is ``None`` when the image alone cannot settle it, which
    for CLIP embeddings is the normal case: measured on the demo corpus, a
    different model of headphones scored image-to-image 0.713 against the
    listing, HIGHER than a genuine photo of the transacted laptop (0.693).
    CLIP encodes semantic category, not instance identity, so asserting a match
    or a mismatch from it would be an overclaim. See docs/RAG_GROUNDING.md.
    """
    match: bool                       # category consistency (see above)
    similarity: float                 # 0..1 combined similarity
    image_similarity: float
    text_similarity: float
    threshold: float = 0.70
    model: str = ""
    mode: str = "demo"
    reason: str = ""
    instance_verified: bool | None = None
    category_consistent: bool | None = None
    # Calibrated probability that the photograph shows the transacted kind of
    # object, from a softmax over candidate descriptions. This is what `match`
    # is thresholded on; the raw similarities above are reported for an analyst
    # reading the case, not used as the test. None for the DEMO stand-in.
    category_probability: float | None = None
    basis: str = ""


@dataclass
class DamageAssessment:
    """Stage B output.

    ``damaged`` is ``None`` when the model abstains -- the decision engine
    already routes that to a human (``decision._qd_product_condition`` returns
    0.33 "inconclusive"), so abstention is a first-class outcome rather than a
    failure.

    ``confidence`` must be a measured quantity. It was previously the literal
    0.75 on every image, which flowed unmodified into the refund calculation.
    """
    damaged: bool | None
    description: str
    severity: str                     # none | minor | moderate | severe | unknown
    severity_score: float             # 0..1
    product_consistent: bool
    confidence: float
    model: str = ""
    mode: str = "demo"
    answers: dict = field(default_factory=dict)
    probabilities: dict = field(default_factory=dict)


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
