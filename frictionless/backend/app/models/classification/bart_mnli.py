"""BARTMNLIClassifier - real zero-shot classification with BART-large-MNLI.

Architecture (Layer 1): spaCy preprocesses (sentence segmentation, entities),
BART-large-MNLI performs zero-shot entailment scoring against the 36 taxonomy
labels. No dispute-specific training data is required.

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

    def __init__(self, device: str | None = None) -> None:
        try:
            from transformers import pipeline  # type: ignore
            import torch  # type: ignore
        except Exception as exc:  # pragma: no cover - depends on environment
            raise ModelUnavailable("torch/transformers not installed") from exc

        self.taxonomy = config.taxonomy()
        self.types = self.taxonomy["types"]
        self._labels = {t["code"]: t["label"] for t in self.types}
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = device
        self._pipe = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli",
            device=0 if device.startswith("cuda") else -1,
        )

    def classify(self, text: str, candidate_codes: list[str] | None = None) -> ClassificationResult:
        codes = candidate_codes or list(self._labels)
        labels = [self._labels[c] for c in codes if c in self._labels]
        out = self._pipe(text, labels, multi_label=False)  # pragma: no cover
        scored = sorted(zip(out["labels"], out["scores"]), key=lambda p: -p[1])  # pragma: no cover
        top_label, top_conf = scored[0]  # pragma: no cover
        code = next(c for c, l in self._labels.items() if l == top_label)  # pragma: no cover
        return ClassificationResult(  # pragma: no cover
            type_code=code,
            label=top_label,
            confidence=round(float(top_conf), 2),
            ranked=[{"code": next(c for c, l in self._labels.items() if l == l2), "label": l2,
                     "score": round(float(s2), 2)} for l2, s2 in scored[:5]],
            model=self.name,
            mode="real",
        )
