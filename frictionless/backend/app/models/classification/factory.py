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
            # Grounded prompt + margin-calibrated confidence (measured on a
            # held-out set; see models/classification/grounded.py). The older
            # bare-label adapter remains as a fallback so a failure here cannot
            # take the whole real mode down.
            from .grounded import GroundedZeroShotClassifier

            _classifier = GroundedZeroShotClassifier()
            _info = info
            return _classifier
        except Exception:
            from ... import config
            if config.AI_MODE == "strict":
                raise
        try:
            from .bart_mnli import BARTMNLIClassifier

            _classifier = BARTMNLIClassifier()
            _info = info
            return _classifier
        except Exception:
            from ... import config
            if config.AI_MODE == "strict":
                raise
            info = dict(info, effective_mode="demo",
                        classification_backend="DeterministicClassifier (DEMO - real model unavailable)")
    _classifier = DeterministicClassifier()
    _info = info
    return _classifier


def reset_cache() -> None:
    """Clear the cached classifier (used by tests to force re-resolution)."""
    global _classifier, _info
    _classifier = _info = None


def classifier_info() -> dict:
    get_classifier()
    return _info or {}
