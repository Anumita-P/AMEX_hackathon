"""Model adapter factory: picks the real model when available, otherwise the
deterministic DEMO fallback. The effective mode is surfaced to the UI."""
from __future__ import annotations

from ...system_info import resolve_ai_mode
from .base import ClassificationModel
from .deterministic import DeterministicClassifier

_classifier: ClassificationModel | None = None
_info: dict | None = None


def get_classifier() -> ClassificationModel:
    global _classifier, _info
    if _classifier is not None:
        return _classifier
    info = resolve_ai_mode()
    if info["effective_mode"] == "real":
        try:
            from .bart_mnli import BARTMNLIClassifier

            _classifier = BARTMNLIClassifier()
            _info = info
            return _classifier
        except Exception:
            info = dict(info, effective_mode="demo",
                        classification_backend="DeterministicClassifier (DEMO - real model unavailable)")
    _classifier = DeterministicClassifier()
    _info = info
    return _classifier


def classifier_info() -> dict:
    get_classifier()
    return _info or {}
