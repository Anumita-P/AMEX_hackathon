"""Model adapter factory: picks the real model when available, otherwise the
deterministic DEMO fallback. The effective mode is surfaced to the UI."""
from __future__ import annotations

from ...system_info import resolve_ai_mode
from .base import ClassificationModel
from .deterministic import DeterministicClassifier

_classifier: ClassificationModel | None = None
_info: dict | None = None


class _WithLocalFallback(ClassificationModel):
    """A hosted classifier that degrades to the local one, per call.

    Constructing the hosted adapter only proves a key exists - it makes no
    network call, deliberately, because a health probe on every startup would
    spend quota. So the first evidence that the hosted model is unusable
    (exhausted quota, a dead network) arrives at classify() time, in the middle
    of a dispute. Failing there would take down a pipeline that has a perfectly
    good local model sitting behind it.

    The result always names the backend that actually answered, so a fallback is
    visible in the UI and the audit trail rather than silent.
    """

    def __init__(self, primary: ClassificationModel) -> None:
        self.primary = primary
        self._local: ClassificationModel | None = None
        self.name = getattr(primary, "name", "hosted classifier")
        self.checkpoint = getattr(primary, "checkpoint", "")
        self.mode = "real"
        self.last_error = ""

    def _fallback(self) -> ClassificationModel:
        if self._local is None:
            try:
                from .grounded import GroundedZeroShotClassifier
                self._local = GroundedZeroShotClassifier()
            except Exception:
                self._local = DeterministicClassifier()
        return self._local

    def classify(self, text: str, candidate_codes: list[str] | None = None):
        try:
            return self.primary.classify(text, candidate_codes)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"[:200]
            local = self._fallback()
            result = local.classify(text, candidate_codes)
            result.notes = list(result.notes or []) + [
                f"hosted classifier unavailable ({self.last_error}); "
                f"classified locally by {getattr(local, 'name', 'local model')}"]
            return result


def get_classifier() -> ClassificationModel:
    global _classifier, _info
    if _classifier is not None:
        return _classifier
    info = resolve_ai_mode()
    if info["effective_mode"] == "real":
        # A language model shown the whole taxonomy can DISCRIMINATE between two
        # close labels; zero-shot entailment scores each label alone and cannot.
        # That is the difference between QD-01 "damaged goods received" and
        # QD-04 "defective / does not work" on a cracked screen found in the
        # box, which the zero-shot backend gets wrong at 0.548 confidence.
        # Opt out with CLASSIFIER_BACKEND=local.
        import os
        if os.environ.get("CLASSIFIER_BACKEND", "").lower() != "local":
            try:
                from .gemini_classifier import GeminiClassifier

                _classifier = _WithLocalFallback(GeminiClassifier())
                _info = info
                return _classifier
            except Exception:
                # Quota, network or a missing key: fall through to the local
                # model, which reports itself as the backend that ran.
                pass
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
