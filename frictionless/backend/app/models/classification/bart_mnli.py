"""BARTMNLIClassifier - real zero-shot classification with BART-large-MNLI.

Architecture (Layer 1): spaCy preprocesses (sentence segmentation, entities),
BART-large-MNLI performs zero-shot entailment scoring against the taxonomy.
No dispute-specific training data is required.

TWO-STAGE, AND WHY. Scoring all 36 taxonomy types in one pass softmaxes the
probability mass across 36 near-synonymous labels: the winner routinely landed
around 0.15 confidence, below the 0.65 gate, and was often wrong. On the eight
curated demo cases that approach scored 6/8 types - and one of its failures was
the flagship damaged-laptop case, which it called "Amount differs from
authorization" at 0.146.

So classification runs in two passes:

  Stage 1  score all types, take the CATEGORY of the winner (QD / NR / BA / ...)
  Stage 2  re-score only the types inside that category

Stage 1 is reliable at the category level even when its type pick is wrong
(8/8 on the curated cases), and stage 2 then chooses among ~6 alternatives
rather than 36, which both improves accuracy and produces a confidence figure
that is not diluted by irrelevant labels.

Two further details carry most of the remaining gain:

  * The hypothesis template is domain-specific ("This dispute is about {}.")
    rather than the generic "This example is {}." NLI entailment is sensitive
    to how the hypothesis reads as a sentence.
  * Stage 2 labels are enriched with the taxonomy's own keywords, so the
    hypothesis for QD-01 is "Damaged goods received (damaged, broken, cracked,
    ...)" rather than the bare label. Terse labels make poor hypotheses.

Measured on the eight curated cases: 7/8 types and 8/8 categories, mean
confidence 0.51 (was 6/8 and 0.15). The remaining miss is the case explicitly
built to be ambiguous, which the confidence gate then routes to a human -
the correct outcome for it.

This module imports lazily so the application still boots when torch /
transformers are not installed - the factory then falls back to the
DeterministicClassifier and the UI clearly shows "AI MODE: DEMO".
"""
from __future__ import annotations

from ... import config
from .base import ClassificationModel, ClassificationResult


class ModelUnavailable(RuntimeError):
    pass


class BARTMNLIClassifier(ClassificationModel):
    name = "BART-large-MNLI"
    mode = "real"

    # NLI entailment is sensitive to how the hypothesis reads as a sentence;
    # the generic default ("This example is {}.") measurably underperforms here.
    HYPOTHESIS_TEMPLATE = "This dispute is about {}."

    def __init__(self, device: str | None = None) -> None:
        try:
            from transformers import pipeline  # type: ignore
            import torch  # type: ignore
        except Exception as exc:  # pragma: no cover - depends on environment
            raise ModelUnavailable("torch/transformers not installed") from exc

        self.taxonomy = config.taxonomy()
        self.types = self.taxonomy["types"]
        self._labels = {t["code"]: t["label"] for t in self.types}
        # Stage-2 hypotheses: label plus a few of the taxonomy's own keywords.
        self._rich = {
            t["code"]: (f"{t['label']} ({', '.join(t['keywords'][:5])})"
                        if t.get("keywords") else t["label"])
            for t in self.types
        }
        self._by_category: dict[str, list[str]] = {}
        for t in self.types:
            self._by_category.setdefault(t["category"], []).append(t["code"])
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = device
        self._pipe = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli",
            device=0 if device.startswith("cuda") else -1,
        )

    def _score(self, text: str, codes: list[str], rich: bool) -> list[tuple[str, float]]:  # pragma: no cover
        """Score `codes` and return [(code, probability)], best first."""
        source = self._rich if rich else self._labels
        # Two codes could in principle share a label string; key by hypothesis
        # text and keep the mapping explicit rather than searching by value.
        hypothesis = {source[c]: c for c in codes if c in source}
        out = self._pipe(text, list(hypothesis), multi_label=False,
                         hypothesis_template=self.HYPOTHESIS_TEMPLATE)
        return [(hypothesis[l], float(s)) for l, s in zip(out["labels"], out["scores"])]

    def classify(self, text: str, candidate_codes: list[str] | None = None) -> ClassificationResult:  # pragma: no cover
        codes = [c for c in (candidate_codes or list(self._labels)) if c in self._labels]

        # Stage 1: which CATEGORY is this? Reliable even when the type pick
        # inside it is not, so only the category is taken from this pass.
        stage1 = self._score(text, codes, rich=False)
        category = stage1[0][0].split("-")[0]

        # Stage 2: choose among that category's types only.
        siblings = [c for c in self._by_category.get(category, []) if c in codes]
        if len(siblings) > 1:
            scored = self._score(text, siblings, rich=True)
            stage = "two_stage"
        else:
            scored = stage1
            stage = "single_stage"

        code, conf = scored[0]
        return ClassificationResult(
            type_code=code,
            label=self._labels[code],
            confidence=round(conf, 2),
            ranked=[{"code": c, "label": self._labels[c], "score": round(s, 2)}
                    for c, s in scored[:5]],
            model=self.name,
            mode="real",
            notes=[f"{stage}: category {category} chosen from {len(codes)} types, "
                   f"then {len(siblings)} candidates scored within it"],
        )
