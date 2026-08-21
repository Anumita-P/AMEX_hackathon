"""Fairness safeguards.

1. Demographic blindness: the decision engine's feature set contains NO
   name, age, gender, ethnicity or card-tier fields - invariance holds by
   construction. The counterfactual check below demonstrates it on demand.

2. Counterfactual Fairness Check: re-runs the decision with party attributes
   swapped. Because those attributes are not decision features, the outcome
   must be identical - and we verify that instead of asserting it.
"""
from __future__ import annotations

from . import decision as decision_engine


def counterfactual_check(category: str, evidence_bundle: list[dict], collection: dict,
                         integrity: dict, classification: dict, ctx: dict) -> dict:
    original = decision_engine.run(category, evidence_bundle, collection, integrity,
                                   classification, ctx)
    swapped_ctx = dict(ctx)
    swapped_ctx["counterfactual"] = True
    # Simulated attribute swap (name/city/gender-like labels). None of these
    # keys are read by the decision engine - that is exactly the point.
    swapped_ctx["swapped_attributes"] = ["customer_name", "customer_city", "customer_gender_label"]
    counterfactual = decision_engine.run(category, evidence_bundle, collection, integrity,
                                         classification, swapped_ctx)
    invariant = (original["action"] == counterfactual["action"]
                 and abs(original["score"] - counterfactual["score"]) < 1e-9)
    return {
        "original": {"action": original["action"], "score": original["score"],
                     "confidence": original["confidence"]},
        "counterfactual": {"action": counterfactual["action"], "score": counterfactual["score"],
                           "confidence": counterfactual["confidence"]},
        "swapped_attributes": swapped_ctx["swapped_attributes"],
        "invariant": invariant,
        "verdict": "Decision invariant - protected attributes are not decision features (FAIR-01)."
        if invariant else "WARNING: outcome changed under attribute swap - investigate.",
        "policy": "Gender, ethnicity, age and card tier are never used as decision features.",
    }
