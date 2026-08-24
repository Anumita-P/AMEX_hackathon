"""Prometheus metrics.

Series names deliberately match the ones Sayantika's Grafana dashboards and
Prometheus alert rules already query (pulled into ops/), so her panels light up
against this pipeline rather than against a second, competing vocabulary. Where
this pipeline has capabilities hers does not - the evidence relevance gate,
document cross-checking, the background job queue - new series are added
alongside rather than renaming anything.

WHAT IS ACTUALLY WORTH WATCHING, and why these and not generic ones.

Request rate and latency are table stakes. Three things matter more:

1. SILENT DEGRADATION. Every layer here falls back gracefully - a missing
   damage head drops Stage B to zero-shot prompting, a missing index drops
   citations to the hand-written KB, absent torch drops everything to DEMO.
   Each is correct behaviour AND a capability loss that is invisible in a
   latency chart. Series are labelled by which backend actually served, so a
   deploy that quietly lost its weights appears as a line on a graph instead of
   as a silent capability loss in production.

2. ABSTENTION RATES. This system's central claim is that it declines to answer
   when it cannot tell. So measure the declining: photographs rejected by the
   gate, documents too degraded to read, cases escalated. A FALL in these is
   the alarming direction - it usually means an upstream signal broke, not that
   the model improved.

3. THE SHAPE OF THE SCORE. Decision scores as a histogram show whether cases
   pile up near a threshold. Mass at +0.40 means small scoring changes flip real
   outcomes, which is exactly when not to touch the weights.

Cardinality is kept low on purpose: dispute type (36 values) is a label, case id
never is.
"""
from __future__ import annotations

import time
from contextlib import contextmanager

try:
    from prometheus_client import (CONTENT_TYPE_LATEST, Counter, Gauge, Histogram,
                                   generate_latest)
    AVAILABLE, _ERROR = True, None
except Exception as exc:                                       # pragma: no cover
    AVAILABLE, _ERROR = False, f"{type(exc).__name__}: {exc}"
    CONTENT_TYPE_LATEST = "text/plain; charset=utf-8"


class _Noop:
    """Stands in when prometheus_client is absent, so instrumentation never
    becomes a reason the application fails to start."""
    def labels(self, *a, **k): return self
    def inc(self, *a, **k): pass
    def observe(self, *a, **k): pass
    def set(self, *a, **k): pass
    def time(self): return _noop_ctx()


@contextmanager
def _noop_ctx():
    yield


def _counter(name, doc, labels=()):
    return Counter(name, doc, labels) if AVAILABLE else _Noop()


def _hist(name, doc, labels=(), buckets=None):
    if not AVAILABLE:
        return _Noop()
    return Histogram(name, doc, labels, buckets=buckets) if buckets else Histogram(name, doc, labels)


def _gauge(name, doc, labels=()):
    return Gauge(name, doc, labels) if AVAILABLE else _Noop()


# ---- series Sayantika's dashboards already query --------------------------
http_requests = _counter("frictionless_http_requests_total",
                         "HTTP requests", ["method", "path", "status"])
decisions = _counter("frictionless_decisions_total",
                     "Decisions issued", ["action", "dispute_type"])
pipeline_duration = _hist("frictionless_pipeline_duration_seconds",
                          "End-to-end resolution time")
stage_duration = _hist("frictionless_pipeline_stage_duration_seconds",
                       "Per-stage time", ["stage"])
decision_score = _hist("frictionless_decision_score",
                       "Decision score distribution", (),
                       buckets=[-1, -.7, -.5, -.25, 0, .2, .3, .4, .5, .7, 1])
classification_confidence = _hist("frictionless_classification_confidence",
                                  "Classification confidence", ())
classification_below_gate = _counter("frictionless_classification_below_gate_total",
                                     "Classifications under the confidence gate")
evidence_items = _counter("frictionless_evidence_items_total",
                          "Evidence items scored", ["band"])
missing_critical = _counter("frictionless_missing_critical_evidence_total",
                            "Cases missing critical evidence")
stage_b_assessments = _counter("frictionless_stage_b_assessments_total",
                               "Damage assessments", ["backend", "mode"])
stage_b_disagreements = _counter("frictionless_stage_b_model_disagreements_total",
                                 "Damage models disagreeing")
rag_retrieval_duration = _hist("frictionless_rag_retrieval_duration_seconds",
                               "Rule retrieval time")
rag_rules_cited = _hist("frictionless_rag_rules_cited", "Rules cited per decision", (),
                        buckets=[0, 1, 2, 3, 5])
backend_available = _gauge("frictionless_backend_available",
                           "1 when a backend is genuinely real, 0 when standing in",
                           ["component"])

# ---- series this pipeline adds -------------------------------------------
# The abstention family. This system's claim is that it declines rather than
# guesses; these are how you check it is still true in production.
evidence_gated = _counter("frictionless_evidence_gated_total",
                          "Photographs refused as unusable condition evidence",
                          ["photo_type"])
documents_read = _counter("frictionless_documents_read_total",
                          "Documents extracted", ["method"])
documents_unreadable = _counter("frictionless_documents_unreadable_total",
                                "Documents too degraded to read reliably")
document_corroboration = _hist("frictionless_document_corroboration",
                               "Agreement between a document and the record", (),
                               buckets=[-1, -.5, 0, .5, 1])
# Queue depth. Threads, not a durable queue - see services/jobs.py - so this is
# also the signal that work was lost to a restart.
jobs_inflight = _gauge("frictionless_resolution_jobs_inflight",
                       "Resolutions queued or running")
jobs_total = _counter("frictionless_resolution_jobs_total",
                      "Resolution jobs finished", ["status"])
notifications = _counter("frictionless_notifications_total",
                         "Notifications emitted", ["channel", "audience", "kind"])


def observe_stage(stage: str, seconds: float) -> None:
    stage_duration.labels(stage=stage).observe(seconds)


def observe_decision(action: str, dispute_type: str, score: float, confidence: float,
                     missing_critical_items: bool) -> None:
    decisions.labels(action=action, dispute_type=dispute_type).inc()
    decision_score.observe(score)
    classification_confidence.observe(confidence)
    if missing_critical_items:
        missing_critical.inc()


def set_backend_state(component: str, is_real: bool) -> None:
    backend_available.labels(component=component).set(1 if is_real else 0)


def render() -> tuple[bytes, str]:
    if not AVAILABLE:
        return (f"# prometheus_client unavailable: {_ERROR}\n".encode(),
                CONTENT_TYPE_LATEST)
    return generate_latest(), CONTENT_TYPE_LATEST
