# Observability — Prometheus + Grafana

Metrics for the resolution pipeline. Optional, like every other capability here:
without `prometheus-client` the app runs unchanged and `/metrics` explains its
own absence rather than returning a 500.

```bash
pip install prometheus-client                      # already in requirements.txt
docker-compose -f ops/docker-compose.yml up -d     # or: docker compose (v2)
```

| Service | URL | Notes |
|---|---|---|
| App metrics | http://localhost:8010/metrics | Prometheus text format |
| Prometheus | http://localhost:9090 | targets, alerts, ad-hoc queries |
| Grafana | **http://localhost:3001** | `admin` / `admin`, anonymous viewing enabled |

> Grafana is on **3001**, not the usual 3000, because 3000 was already taken on
> the dev machine. Change the port mapping in `docker-compose.yml` if you prefer
> 3000 — the container port stays 3000 either way.

The app is deliberately **not** containerised. It runs on the host so it can use
the GPU, which is the entire point of `AI_MODE=real`. Prometheus reaches it via
`host.docker.internal:8010` (`extra_hosts` supplies that on Linux).

---

## What is measured, and why these series

Request rate and p99 are included but are not the interesting part. Three things
are specific to this system:

**1. Silent capability loss.** The design rests on honest fallback — a missing
checkpoint drops Stage B to `ZERO_SHOT`, a missing FAISS index drops explanations
to their deterministic citation, absent torch drops everything to `DEMO`. Each is
*correct behaviour* and a real capability loss, and none of it shows up in a
latency chart. The service keeps returning 200s; it just stops being grounded.

`frictionless_stage_b_assessments_total` is labelled by **provenance mode** so a
deployment that quietly lost its weights becomes a line on a graph instead of a
silent capability loss in production.

**2. Decision mix.** Auto-resolution and escalation rates are the business
numbers. Escalation is how the system says *"I don't know"* — a **fall** in it
looks like an improvement and usually means an upstream signal broke.

**3. Shape of the score.** `frictionless_decision_score` as a histogram shows
whether cases pile up near a threshold. Mass at +0.40 means small weight changes
will flip real outcomes — precisely when not to touch the weights.

### Series

| Metric | Type | Labels |
|---|---|---|
| `frictionless_decisions_total` | counter | action, dispute_type, category |
| `frictionless_decision_score` | histogram | — |
| `frictionless_decision_confidence` | histogram | — |
| `frictionless_refund_amount_inr` | histogram | — |
| `frictionless_stage_b_assessments_total` | counter | **provenance**, damaged, severity |
| `frictionless_stage_a_verifications_total` | counter | result, mode |
| `frictionless_stage_b_model_disagreements_total` | counter | — |
| `frictionless_classifications_total` | counter | dispute_type, model, mode |
| `frictionless_classification_confidence` | histogram | mode |
| `frictionless_rag_retrievals_total` | counter | available |
| `frictionless_rag_retrieval_duration_seconds` | histogram | — |
| `frictionless_rag_rules_cited` | histogram | — |
| `frictionless_evidence_completeness` | histogram | — |
| `frictionless_evidence_items_total` | counter | band |
| `frictionless_missing_critical_evidence_total` | counter | — |
| `frictionless_integrity_flags_total` | counter | — |
| `frictionless_pipeline_stage_duration_seconds` | histogram | stage |
| `frictionless_pipeline_duration_seconds` | histogram | — |
| `frictionless_backend_available` | gauge | component |
| `frictionless_http_requests_total` | counter | method, endpoint, status |

### Cardinality

Dispute **type** (36 values) is a label. A dispute **id** never is, and HTTP
labels use the route *template* (`/api/cases/{case_id}`), never the resolved
path. `tests/test_observability.py::test_no_unbounded_labels` enforces both.

This is not hypothetical — the first version of the middleware read
`request.scope["route"]` *before* calling the handler, where it is not yet
populated, and silently fell back to the concrete path. Every dispute id became
its own time series. The test caught it; the fix is to read the route after the
response.

---

## Alerts

Eight rules in `prometheus/alerts.yml`, grouped by what actually goes wrong:

| Alert | Fires when | Why it matters |
|---|---|---|
| `StageBNotGrounded` | ZERO_SHOT assessments appear | weights missing; 0.05 grounded uplift not applied |
| `RagIndexUnavailable` | rag_index gauge is 0 | explanations lose supporting citations |
| `DegradedToDemoMode` | ai_real_mode is 0 for 10m | expected without torch; alert if unexpected |
| `EscalationRateCollapsed` | escalations < 5% | looks like improvement, usually a broken signal |
| `AutoApprovalRateSpike` | auto-approvals > 60% | highest-cost failure — this moves money |
| `ModelDisagreementHigh` | head vs BLIP disagree > 25% | drift or out-of-distribution input |
| `PipelineErrors` | 5xx rate > 0.1/s | ordinary operational alert |
| `PipelineSlow` | p95 resolution > 90s | REAL mode is seconds, not minutes |

---

## Dashboard

`grafana/dashboards/frictionless-overview.json` — auto-provisioned into a
**Frictionless** folder, 16 panels in five rows. The first row is deliberately
the capability row rather than a traffic graph: the first question about this
system is *"is it actually doing what it claims right now?"*

To demo an alert firing, stop the app and watch `frictionless_backend_available`
drop, or move `backend/app/models/vision/artifacts/blip_vqa_damage/` aside and
watch Stage B fall to `ZERO_SHOT` on the next case.

---

## Production caveats

`/metrics` is unauthenticated on the app port — right for a prototype, wrong for
production, where it belongs on an internal port or behind auth. The series names
alone describe the decision engine.

Grafana ships `admin`/`admin` with anonymous viewing enabled so the dashboards
open without credentials. Neither is acceptable outside a demo.
