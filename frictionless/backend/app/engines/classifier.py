"""Layer 1 orchestration: preprocess (spaCy) -> classify (model adapter) ->
validate the cardholder's dropdown selection against the free text.

Output is always an INTERNAL taxonomy type. Network mapping happens later.
"""
from __future__ import annotations

import time

from ..models import nlp_preprocess
from ..models.classification.factory import get_classifier
from .. import config

def gate_for(model_name: str) -> float:
    """Confidence gate for this backend.

    Confidence scales differ per classifier, so the gate is looked up by model
    name and only falls back to the shared default when the backend has no
    calibrated entry of its own.
    """
    cfg = config.decision_config()
    return float(cfg.get("classification_gates", {}).get(
        model_name, cfg["classification_confidence_gate"]))

DROPDOWN_TO_CATEGORY = {
    "fraud": "FR", "unauthorized": "FR", "not received": "NR", "non-receipt": "NR",
    "damaged": "QD", "quality": "QD", "not as described": "QD", "wrong item": "QD",
    "duplicate": "BA", "billing": "BA", "incorrect amount": "BA", "refund": "BA",
    "authorization": "AR", "recurring": "AR", "subscription charge": "AR",
    "service": "SP", "services": "SP", "booking": "SP",
}


def run(text: str, dropdown: str | None = None, as_of=None) -> dict:
    """`as_of` is the dispute's filing date.

    A type that did not exist when the dispute was filed is not a candidate for
    it. Without this, adding the CR family re-classified a case that had been
    resolving correctly for months - see backend/app/rules/effective.py.
    """
    t0 = time.perf_counter()
    prep = nlp_preprocess.preprocess(text)
    clf = get_classifier()
    from ..rules import effective
    candidates = effective.type_codes_as_of(as_of) if as_of else None
    result = clf.classify(text, candidates)
    tax = {t["code"]: t for t in config.taxonomy()["types"]}
    ttype = tax[result.type_code]

    dropdown_category = None
    dropdown_validated = True
    mismatch_note = None
    if dropdown:
        dl = dropdown.lower()
        for key, cat in DROPDOWN_TO_CATEGORY.items():
            if key in dl:
                dropdown_category = cat
                break
        if dropdown_category and dropdown_category != ttype["category"]:
            dropdown_validated = False
            mismatch_note = (f"Dropdown selection '{dropdown}' implies category "
                             f"{dropdown_category}, but the description classifies as "
                             f"{ttype['category']} ({result.type_code}). NLP overrides the dropdown.")

    gate = gate_for(result.model)
    above_gate = result.confidence >= gate
    return {
        "type_code": result.type_code,
        "label": result.label,
        "category": ttype["category"],
        "confidence": result.confidence,
        "above_confidence_gate": above_gate,
        "confidence_gate": gate,
        "requires_human_classification": not above_gate,
        "ranked": result.ranked,
        "model": result.model,
        "mode": result.mode,
        "nlp_backend": prep["backend"],
        "entities": prep["entities"][:8],
        "amounts_inr": prep["amounts_inr"],
        "dropdown_validated": dropdown_validated,
        "mismatch_note": mismatch_note,
        "notes": result.notes,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        # Which ruleset decided this, so the decision stays reproducible.
        "ruleset": __import__("app.rules.effective", fromlist=["x"]).ruleset_stamp(as_of),
    }
