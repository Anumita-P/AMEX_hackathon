"""Prometheus metrics for the dispute resolution pipeline.

WHAT IS WORTH MEASURING HERE, and why these series and not generic ones.

Request rates and p99 latency are table stakes and are included, but they are
not what makes this system worth monitoring. Three things are:

1. SILENT DEGRADATION. The whole design rests on honest fallback - a missing
   checkpoint drops Stage B from GROUNDED_CALIBRATED to ZERO_SHOT, a missing
   FAISS index drops explanations to their deterministic citation, absent torch
   drops everything to DEMO. Each of those is correct behaviour AND a capability
   loss that is invisible in a latency chart. `frictionless_stage_b_assessments_total`
   is labelled by provenance mode precisely so a deploy that quietly lost its
   weights shows up as a line on a graph instead of as a judge's question.

2. DECISION MIX. Auto-resolution rate and escalation rate are the business
   numbers. A sudden swing in either - especially a fall in escalations, which
   looks like "improvement" - is the signature of a broken upstream signal, not
   a better model. Escalation is the system's way of saying "I don't know";
   watch for it disappearing.

3. THE SHAPE OF THE SCORE. `decision_score` as a histogram shows whether cases
   cluster near a threshold boundary. Mass piling up at +0.40 means small
   scoring changes will flip real outcomes, which is exactly when to be careful
   about touching weights.

Cardinality is kept deliberately low: dispute TYPE (36 values) is recorded,
case id is never a label.
"""
from __future__ import annotations

import time
from contextlib import contextmanager

try:
    from prometheus_client import (CONTENT_TYPE_LATEST, CollectorRegistry, Counter,
                                   Gauge, Histogram, generate_latest)

    METRICS_AVAILABLE = True
    _IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - depends on environment
    METRICS_AVAILABLE = False
    _IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
    CONTENT_TYPE_LATEST = "text/plain; charset=utf-8"


NAMESPACE = "frictionless"

if METRICS_AVAILABLE:
    REGISTRY = CollectorRegistry(auto_describe=True)

    # ---------------------------------------------------------------- HTTP --
    http_requests = Counter(
        f"{NAMESPACE}_http_requests_total", "HTTP requests served.",
        ["method", "endpoint", "status"], registry=REGISTRY)
    http_latency = Histogram(
        f"{NAMESPACE}_http_request_duration_seconds", "HTTP request latency.",
        ["method", "endpoint"],
        buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30),
        registry=REGISTRY)

    # ------------------------------------------------------------ pipeline --
    # Buckets stretch to 60s because REAL mode runs CLIP + BLIP + BART on a
    # laptop GPU; a 30s image-analysis stage is normal there, not an incident.
    stage_duration = Histogram(
        f"{NAMESPACE}_pipeline_stage_duration_seconds",
        "Duration of one pipeline stage.", ["stage"],
        buckets=(0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 60),
        registry=REGISTRY)
    pipeline_runs = Counter(
        f"{NAMESPACE}_pipeline_runs_total", "Completed pipeline runs.",
        ["ai_mode", "outcome"], registry=REGISTRY)
    pipeline_duration = Histogram(
        f"{NAMESPACE}_pipeline_duration_seconds", "End-to-end resolution time.",
        buckets=(0.1, 0.5, 1, 2, 5, 10, 30, 60, 120), registry=REGISTRY)

    # ------------------------------------------------------------ decision --
    decisions = Counter(
        f"{NAMESPACE}_decisions_total", "Decisions by action and dispute type.",
        ["action", "dispute_type", "category"], registry=REGISTRY)
    decision_score = Histogram(
        f"{NAMESPACE}_decision_score",
        "Decision score (-1 merchant .. +1 card member).",
        buckets=(-1, -0.7, -0.4, -0.25, 0, 0.2, 0.4, 0.6, 0.8, 1),
        registry=REGISTRY)
    decision_confidence = Histogram(
        f"{NAMESPACE}_decision_confidence", "Confidence attached to a decision.",
        buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
        registry=REGISTRY)
    refund_amount = Histogram(
        f"{NAMESPACE}_refund_amount_inr", "Refund amount when auto-approved (INR).",
        buckets=(500, 2000, 5000, 10000, 25000, 50000, 100000, 250000),
        registry=REGISTRY)
    integrity_flags = Counter(
        f"{NAMESPACE}_integrity_flags_total",
        "Integrity flags raised (advisory - forces review, never denies).",
        registry=REGISTRY)
    integrity_overrides = Counter(
        f"{NAMESPACE}_integrity_overrides_total",
        "Automated decisions withheld because integrity forced human review.",
        registry=REGISTRY)

    # ----------------------------------------------- classification / vision --
    classifications = Counter(
        f"{NAMESPACE}_classifications_total", "Classifications by type and backend.",
        ["dispute_type", "model", "mode"], registry=REGISTRY)
    classification_confidence = Histogram(
        f"{NAMESPACE}_classification_confidence", "Classifier confidence.",
        ["mode"], buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 0.9, 1.0),
        registry=REGISTRY)
    below_gate = Counter(
        f"{NAMESPACE}_classification_below_gate_total",
        "Classifications under the configured confidence gate.", registry=REGISTRY)

    stage_a = Counter(
        f"{NAMESPACE}_stage_a_verifications_total",
        "Stage A product verification outcomes.", ["result", "mode"], registry=REGISTRY)
    stage_b = Counter(
        f"{NAMESPACE}_stage_b_assessments_total",
        "Stage B damage assessments by GROUNDING PROVENANCE - the series that "
        "reveals a deployment silently losing its fine-tuned weights.",
        ["provenance", "damaged", "severity"], registry=REGISTRY)
    model_disagreements = Counter(
        f"{NAMESPACE}_stage_b_model_disagreements_total",
        "Calibrated head and BLIP describer disagreed on damaged/not-damaged.",
        registry=REGISTRY)

    # ----------------------------------------------------------------- RAG --
    retrievals = Counter(
        f"{NAMESPACE}_rag_retrievals_total", "Rule retrievals attempted.",
        ["available"], registry=REGISTRY)
    retrieval_latency = Histogram(
        f"{NAMESPACE}_rag_retrieval_duration_seconds", "Rule retrieval latency.",
        buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1), registry=REGISTRY)
    rules_cited = Histogram(
        f"{NAMESPACE}_rag_rules_cited", "Supporting rules attached per explanation.",
        buckets=(0, 1, 2, 3, 4, 5), registry=REGISTRY)

    # ------------------------------------------------------------ evidence --
    evidence_completeness = Histogram(
        f"{NAMESPACE}_evidence_completeness", "Weighted evidence completeness.",
        buckets=(0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0), registry=REGISTRY)
    missing_critical = Counter(
        f"{NAMESPACE}_missing_critical_evidence_total",
        "Cases missing at least one critical evidence item.", registry=REGISTRY)
    evidence_bands = Counter(
        f"{NAMESPACE}_evidence_items_total", "Scored evidence items by band.",
        ["band"], registry=REGISTRY)

    # --------------------------------------------------------- backend state --
    backend_state = Gauge(
        f"{NAMESPACE}_backend_available",
        "1 when a real backend is loaded, 0 when degraded to DEMO/unavailable.",
        ["component"], registry=REGISTRY)


# --------------------------------------------------------------------------- #
# recording helpers - every one is a no-op when the dependency is absent
# --------------------------------------------------------------------------- #
def _num(value, default=0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def record_http(method: str, endpoint: str, status: int, seconds: float) -> None:
    """Record one finished request.

    Must be called AFTER routing: `request.scope["route"]` is not populated
    until the router has matched, so labelling on the way in captures the
    concrete path (`/api/cases/D-5b17af49`) instead of the template. That is
    unbounded cardinality and will take a Prometheus server down.
    """
    if not METRICS_AVAILABLE:
        return
    http_latency.labels(method, endpoint).observe(max(0.0, _num(seconds)))
    http_requests.labels(method, endpoint, str(status)).inc()


@contextmanager
def track_request(method: str, endpoint: str):
    """Time one HTTP request; the caller supplies the final status."""
    if not METRICS_AVAILABLE:
        yield lambda status: None
        return
    box = {"status": 500}
    t0 = time.perf_counter()
    try:
        yield lambda status: box.__setitem__("status", status)
    finally:
        http_latency.labels(method, endpoint).observe(time.perf_counter() - t0)
        http_requests.labels(method, endpoint, str(box["status"])).inc()


def record_stage(stage: str, elapsed_ms: float) -> None:
    if METRICS_AVAILABLE:
        stage_duration.labels(stage).observe(_num(elapsed_ms) / 1000.0)


def record_classification(cls: dict, gate: float) -> None:
    if not METRICS_AVAILABLE or not cls:
        return
    mode = cls.get("mode", "unknown")
    classifications.labels(cls.get("type_code", "unknown"),
                           cls.get("model", "unknown"), mode).inc()
    conf = _num(cls.get("confidence"), 0.0)
    classification_confidence.labels(mode).observe(conf)
    if conf < _num(gate, 0.65):
        below_gate.inc()


def record_image_analysis(ai: dict) -> None:
    """Stage A result + Stage B provenance for one analysed image."""
    if not METRICS_AVAILABLE or not ai:
        return
    ver = ai.get("verification") or {}
    dmg = ai.get("damage") or {}
    prov = dmg.get("provenance") or {}

    stage_a.labels("match" if ver.get("match") else "mismatch",
                   ver.get("mode", "unknown")).inc()
    stage_b.labels(str(prov.get("mode", "UNKNOWN")),
                   str(bool(dmg.get("damaged"))).lower(),
                   str(dmg.get("severity", "unknown"))).inc()
    if prov.get("model_agreement") == "disagree":
        model_disagreements.inc()


def record_evidence(collection: dict, scored: list | None = None) -> None:
    if not METRICS_AVAILABLE:
        return
    if collection:
        evidence_completeness.observe(
            _num(collection.get("weighted_completeness",
                                collection.get("completeness", 0.0))))
        if collection.get("missing_critical"):
            missing_critical.inc()
    for row in (scored or []):
        band = row.get("band")
        if band:
            evidence_bands.labels(band).inc()


def record_retrieval(available: bool, seconds: float, n_rules: int) -> None:
    if not METRICS_AVAILABLE:
        return
    retrievals.labels("true" if available else "false").inc()
    retrieval_latency.observe(max(0.0, _num(seconds)))
    rules_cited.observe(_num(n_rules))


def record_decision(decision: dict, cls: dict, integrity: dict) -> None:
    if not METRICS_AVAILABLE or not decision:
        return
    decisions.labels(decision.get("action", "unknown"),
                     (cls or {}).get("type_code", "unknown"),
                     (cls or {}).get("category", "unknown")).inc()
    decision_score.observe(_num(decision.get("score")))
    decision_confidence.observe(_num(decision.get("confidence")))
    if decision.get("refund_amount"):
        refund_amount.observe(_num(decision["refund_amount"]))
    if (integrity or {}).get("flag"):
        integrity_flags.inc()
    if decision.get("integrity_override"):
        integrity_overrides.inc()


def record_pipeline_run(ai_mode: str, outcome: str, seconds: float) -> None:
    if METRICS_AVAILABLE:
        pipeline_runs.labels(ai_mode or "unknown", outcome or "unknown").inc()
        pipeline_duration.observe(max(0.0, _num(seconds)))


def set_backend_state(component: str, available: bool) -> None:
    if METRICS_AVAILABLE:
        backend_state.labels(component).set(1 if available else 0)


def refresh_backend_state() -> None:
    """Publish which real backends are actually loaded.

    Called on each scrape so the gauges reflect the process as it is now, not
    as it was at startup - a model can fail to load lazily, long after boot.
    """
    if not METRICS_AVAILABLE:
        return
    try:
        from ..system_info import resolve_ai_mode

        info = resolve_ai_mode()
        set_backend_state("torch", bool(info.get("torch_installed")))
        set_backend_state("transformers", bool(info.get("transformers_installed")))
        set_backend_state("ai_real_mode", info.get("effective_mode") == "real")
        set_backend_state("gpu", bool((info.get("gpu") or {}).get("cuda_available")))
        set_backend_state("rag_index",
                          bool((info.get("retrieval_backend") or {}).get("available")))
    except Exception:
        pass
    try:
        from ..models.vision.factory import vision_info

        g = vision_info().get("grounding") or {}
        set_backend_state("stage_b_grounded", bool(g.get("grounded")))
    except Exception:
        pass


def render_latest() -> tuple[bytes, str]:
    """(payload, content_type) for the /metrics endpoint."""
    if not METRICS_AVAILABLE:
        body = ("# prometheus-client is not installed, so no metrics are exported.\n"
                f"# reason: {_IMPORT_ERROR}\n"
                "# install with: pip install prometheus-client\n").encode()
        return body, "text/plain; charset=utf-8"
    refresh_backend_state()
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST


def metrics_info() -> dict:
    return {"available": METRICS_AVAILABLE, "reason": _IMPORT_ERROR,
            "endpoint": "/metrics", "namespace": NAMESPACE}
