"""MockVisionModel / MockDamageAssessmentModel - deterministic DEMO inference.

For curated demo evidence the results are PRECOMPUTED (hand-verified against
the synthetic images) and identical on every run. For any other image a
stable hash-derived value is produced so behaviour is reproducible.

The UI always labels these results "DEMO INFERENCE" - the system never
claims a neural model ran when it did not.
"""
from __future__ import annotations

import hashlib
import os

from .base import (VisionModel, DamageAssessmentModel,
                   ProductVerification, DamageAssessment)

# Precomputed Stage A results, keyed by uploaded-image filename.
PRECOMPUTED_VERIFICATION = {
    "ev_laptop_damage.jpg": dict(similarity=0.82, image_similarity=0.84, text_similarity=0.79, match=True,
                                 reason="Image matches the Laptop Pro X listing reference (CLIP-style dual similarity, DEMO)."),
    "ev_laptop_packaging.jpg": dict(similarity=0.77, image_similarity=0.80, text_similarity=0.73, match=True,
                                    reason="Packaging photo consistent with Laptop Pro X retail box (DEMO)."),
    "ev_headphones_received.jpg": dict(similarity=0.41, image_similarity=0.38, text_similarity=0.45, match=False,
                                       reason="Received item visually differs from the SoundMax Pro ANC listing (DEMO)."),
    "ev_sku_label.jpg": dict(similarity=0.44, image_similarity=0.42, text_similarity=0.47, match=False,
                             reason="SKU label does not match the ordered SKU (DEMO)."),
    "ev_desk_finish.jpg": dict(similarity=0.71, image_similarity=0.72, text_similarity=0.69, match=True,
                               reason="Image consistent with the OakCraft desk listing, finish condition unclear (DEMO)."),
}

# Precomputed Stage B results.
PRECOMPUTED_DAMAGE = {
    "ev_laptop_damage.jpg": dict(damaged=True, severity="severe", severity_score=0.90, confidence=0.86,
                                 description="Cracked display panel with visible fracture lines radiating from the lower-left corner.",
                                 product_consistent=True,
                                 answers={"Q1": "Yes", "Q2": "Cracked display with fracture lines", "Q3": "severe", "Q4": "Yes"}),
    "ev_laptop_packaging.jpg": dict(damaged=False, severity="none", severity_score=0.0, confidence=0.80,
                                    description="Retail packaging with foam inserts; no visible damage.",
                                    product_consistent=True,
                                    answers={"Q1": "No", "Q2": "No damage visible", "Q3": "none", "Q4": "Yes"}),
    "ev_headphones_received.jpg": dict(damaged=False, severity="none", severity_score=0.0, confidence=0.82,
                                       description="Headphones appear intact but are a different, basic model without ANC ear-cup styling.",
                                       product_consistent=False,
                                       answers={"Q1": "No", "Q2": "No physical damage", "Q3": "none", "Q4": "No - different model"}),
    "ev_sku_label.jpg": dict(damaged=False, severity="none", severity_score=0.0, confidence=0.88,
                             description="Label reads model SMS-LT-BLK (SoundMax Lite), ordered SKU was SMS-PRO-ANC.",
                             product_consistent=False,
                             answers={"Q1": "No", "Q2": "No damage", "Q3": "none", "Q4": "No"}),
    "ev_desk_finish.jpg": dict(damaged=None, severity="minor", severity_score=0.25, confidence=0.48,
                               description="Possible faint surface irregularity; inconclusive - lighting makes finish assessment uncertain.",
                               product_consistent=True,
                               answers={"Q1": "Unclear", "Q2": "Faint surface irregularity, inconclusive", "Q3": "minor (uncertain)", "Q4": "Yes"}),
}


def _stable_unit(key: str) -> float:
    h = hashlib.sha256(key.encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


class MockVisionModel(VisionModel):
    name = "MockVisionModel"
    checkpoint = None
    mode = "demo"

    def verify_product(self, image_path, reference_image, product_text) -> ProductVerification:
        fname = os.path.basename(image_path or "")
        pre = PRECOMPUTED_VERIFICATION.get(fname)
        if pre:
            sim, i2i, i2t, match, reason = pre["similarity"], pre["image_similarity"], pre["text_similarity"], pre["match"], pre["reason"]
        else:
            u = _stable_unit(fname + (product_text or ""))
            sim = round(0.35 + 0.55 * u, 3)
            i2i = round(min(1.0, sim + 0.03), 3)
            i2t = round(max(0.0, sim - 0.04), 3)
            match = sim >= 0.70
            reason = "Hash-derived deterministic similarity (DEMO - no curated precompute)."
        return ProductVerification(match=match, similarity=sim, image_similarity=i2i, text_similarity=i2t,
                                   threshold=0.70, model=self.name, mode="demo", reason=reason)


class MockDamageAssessmentModel(DamageAssessmentModel):
    name = "MockDamageAssessmentModel"
    checkpoint = None
    mode = "demo"

    # DEMO results are precomputed, not inferred - never labelled as grounded.
    PROVENANCE = {
        "mode": "DEMO",
        "model": "precomputed deterministic inference (no neural model ran)",
        "note": "not grounded in real damage imagery; values are hand-verified fixtures",
    }

    def assess(self, image_path, product_type) -> DamageAssessment:
        fname = os.path.basename(image_path or "")
        pre = PRECOMPUTED_DAMAGE.get(fname)
        if pre:
            return DamageAssessment(model=self.name, mode="demo",
                                    provenance=dict(self.PROVENANCE), **pre)
        u = _stable_unit("dmg:" + fname)
        damaged = u > 0.66
        sev = "minor" if damaged else "none"
        return DamageAssessment(
            damaged=damaged, description="No precomputed assessment; deterministic placeholder (DEMO).",
            severity=sev, severity_score=0.3 if damaged else 0.0, product_consistent=True,
            confidence=0.4, model=self.name, mode="demo",
            answers={"Q1": "Yes" if damaged else "No", "Q2": "-", "Q3": sev, "Q4": "Yes"},
            provenance=dict(self.PROVENANCE),
        )
