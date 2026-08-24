"""GroundedZeroShotClassifier — taxonomy-grounded, margin-calibrated zero-shot.

Replaces the flat bare-label classifier in `bart_mnli.py`, which two measured
defects made unusable in REAL mode (docs/RAG_GROUNDING.md §3):

D7  *Label attraction.*  Entailment was scored with the library-default
    hypothesis "This example is {label}.", against bare labels.  The label
    "Amount differs from authorization" (AR-02) then attracted any description
    mentioning a sum of money — routing Rahul's cracked-laptop claim (QD-01)
    into the authorization category, which swaps the entire evidence matrix and
    drops `product_condition`, and with it the damage photograph, out of the
    decision.

D0  *Uncalibrated confidence.*  A softmax over 36 labels spreads probability so
    thinly that a strong top-1 scores ~0.34.  The gate (0.65) had been tuned
    against the DEMO classifier's quite different formula, so REAL mode flagged
    8/8 cases `requires_human_classification`.

Two changes, both measured on a held-out set before adoption:

1. **Hypothesis framing.**  `"The customer's complaint is about {}."` frames the
   text as a complaint, which is what a dispute description is.  Selected over
   four alternatives on 18 held-out cases the variants were not tuned on
   (`evaluation/classification_holdout.json`).

2. **Margin confidence.**  `p_top / (p_top + p_second)` instead of the raw
   softmax.  This does not depend on how many labels were scored, so it is
   comparable across backends and against a fixed gate.

*A hierarchical category-then-type variant was implemented and rejected*: it
scored 9/18 held-out against this design's 12/18.  Hand-written category
descriptions separated the six categories worse than the flat 36-way vote did.
Recorded here so the negative result is not silently repeated.

Measured, n=26 (8 curated + 18 held-out):

    type accuracy      19/26 (73%)
    category accuracy  22/26 (85%)
    above margin 0.60  17/26, of which 82% type-correct / 88% category-correct
    below margin 0.60   9/26, of which 56% type-correct  -> routed to a human

The confidence gate is therefore a measured operating point, not an inherited
constant. See `docs/RAG_GROUNDING.md` for the full accuracy-vs-margin curve.
"""
from __future__ import annotations

import os

from ... import config
from .base import ClassificationModel, ClassificationResult

HYPOTHESIS_TEMPLATE = "The customer's complaint is about {}."

# Swappable via CLASSIFIER_CHECKPOINT so a model upgrade is a config change and
# can be benchmarked (scripts/bench_classifier.py) before it is adopted.
# Selected by measurement on 18 held-out cases (scripts/bench_classifier.py):
#   deberta-v3-large-zeroshot-v2.0   type 16/18   category 18/18   <-- adopted
#   facebook/bart-large-mnli         type 12/18   category 15/18
#   deberta-v3-base-zeroshot-v2.0    type 10/18   category 14/18
# The base variant is NOT a safe downgrade: it scores below the model it would
# replace. Category accuracy is what matters most - it selects the evidence
# matrix and the decision dimensions, so a category error changes the whole
# pipeline, while a within-category type error usually does not.
DEFAULT_CHECKPOINT = os.environ.get(
    "CLASSIFIER_CHECKPOINT", "MoritzLaurer/deberta-v3-large-zeroshot-v2.0")


def margin_confidence(scores: list[float]) -> float:
    """Top-vs-runner-up margin. Independent of the candidate-set size."""
    if not scores:
        return 0.0
    top = scores[0]
    second = scores[1] if len(scores) > 1 else 0.0
    return top / (top + second) if (top + second) else 0.0


class GroundedZeroShotClassifier(ClassificationModel):
    mode = "real"

    def __init__(self, device: str | None = None, checkpoint: str | None = None) -> None:
        self.checkpoint = checkpoint or DEFAULT_CHECKPOINT
        # The reported name carries the actual checkpoint, so the UI and the
        # per-backend confidence gate can never drift from what really loaded.
        short = self.checkpoint.split("/")[-1]
        self.name = f"{short} (grounded prompt, margin-calibrated)"
        try:
            from transformers import pipeline  # type: ignore
            import torch  # type: ignore
        except Exception as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("torch/transformers not installed") from exc

        self.types = config.taxonomy()["types"]
        self._label_to_code = {t["label"]: t["code"] for t in self.types}
        self._by_code = {t["code"]: t for t in self.types}

        if device is None:
            # Apple Silicon exposes MPS, which the original adapters did not
            # check for -- on a Mac they silently ran on CPU.
            device = ("cuda:0" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available()
                      else "cpu")
        self.device = device
        self._pipe = pipeline("zero-shot-classification",
                              model=self.checkpoint, device=device)

    def classify(self, text: str, candidate_codes: list[str] | None = None) -> ClassificationResult:
        labels = [t["label"] for t in self.types
                  if not candidate_codes or t["code"] in set(candidate_codes)]
        labels = labels or [t["label"] for t in self.types]

        out = self._pipe(text, labels, multi_label=False,
                         hypothesis_template=HYPOTHESIS_TEMPLATE)
        ranked = list(zip(out["labels"], out["scores"]))
        top_label, _ = ranked[0]
        code = self._label_to_code[top_label]
        confidence = round(margin_confidence(list(out["scores"])), 3)

        return ClassificationResult(
            type_code=code,
            label=top_label,
            confidence=confidence,
            ranked=[{"code": self._label_to_code[l], "label": l, "score": round(float(s), 3)}
                    for l, s in ranked[:5]],
            model=self.name,
            mode="real",
            notes=[
                f"Zero-shot entailment over {len(labels)} taxonomy labels, "
                f"hypothesis template {HYPOTHESIS_TEMPLATE!r}.",
                f"Confidence {confidence:.2f} is the top-vs-runner-up margin "
                f"(runner-up: {ranked[1][0] if len(ranked) > 1 else 'n/a'}), not a "
                f"36-way softmax, so it is comparable against the gate.",
                "Gate calibrated on 26 labelled cases; see docs/RAG_GROUNDING.md.",
            ],
        )
