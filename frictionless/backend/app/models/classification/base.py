"""ClassificationModel interface (Layer 1).

Two interchangeable implementations:
  * BARTMNLIClassifier      - real zero-shot model (BART-large-MNLI)
  * DeterministicClassifier - auditable keyword/semantic-rule fallback (DEMO)

The classifier maps free text to the INTERNAL taxonomy first. Network reason
codes are resolved later by the Network Mapping layer - never directly here.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ClassificationResult:
    type_code: str
    label: str
    confidence: float                      # 0..1
    ranked: list[dict] = field(default_factory=list)   # [{code, label, score}]
    model: str = ""
    mode: str = "demo"                     # "real" | "demo"
    notes: list[str] = field(default_factory=list)


class ClassificationModel:
    """Interface every classifier implements."""

    name = "base"
    mode = "demo"

    def classify(self, text: str, candidate_codes: list[str] | None = None) -> ClassificationResult:
        raise NotImplementedError
