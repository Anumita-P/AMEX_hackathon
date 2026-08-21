"""The four Stage-B VQA questions - defined ONCE, imported everywhere.

Fine-tuned behaviour only transfers when inference asks the questions using the
training phrasing. The integration guide flags this as a "keep in sync" hazard
between `prepare_vqa_dataset.py` and the runtime adapter; defining the strings
in one module removes the hazard instead of documenting it.

Both the dataset builder and the runtime adapter import from here. Changing a
question string invalidates any existing fine-tuned checkpoint, so bump
QUESTION_SET_VERSION when you do - the adapter records it in provenance and
warns when a checkpoint was trained against a different set.
"""
from __future__ import annotations

QUESTION_SET_VERSION = "1.0"

Q_DAMAGED = "is this item damaged or broken?"
Q_SEVERITY = "rate the severity of damage: minor, moderate, or severe"
Q_DESCRIBE = "what damage is visible on this item?"
Q_CONSISTENT = "is this a {product_type}?"

# Severity vocabulary the rule engine consumes. The adapter constrains BLIP's
# free-text answer into exactly these labels - the second sense of "grounding":
# not just anchoring judgments in real data, but constraining outputs to the
# fixed schema downstream code expects.
SEVERITY_ORDER = ("severe", "moderate", "minor")
SEVERITY_SCORE = {"none": 0.0, "minor": 0.33, "moderate": 0.66, "severe": 0.9}


def consistency_question(product_type: str) -> str:
    return Q_CONSISTENT.format(product_type=product_type or "product")


def parse_severity(answer: str, damaged: bool) -> str:
    """Map a free-text severity answer onto the fixed label set."""
    if not damaged:
        return "none"
    low = (answer or "").lower()
    for label in SEVERITY_ORDER:
        if label in low:
            return label
    # Damage was asserted but severity was unparseable: 'moderate' is the
    # honest middle, and never the value that most favours either party.
    return "moderate"
