# Frictionless — Project Documentation (Part 1: Overview, Lifecycle, Journeys, Quality)

> Part 1 of the Frictionless technical documentation set.
> Status tags used throughout: **[IMPLEMENTED]**, **[MVP]**, **[FUTURE]**, **[PRODUCTION RECOMMENDATION]**.
> All data shown is synthetic demo data; identities are fictional.

---

## Section 1 — Executive Overview

### 1.1 What Frictionless is

Frictionless is an **evidence-orchestration and explainable decision-support system** for
credit-card dispute (chargeback) resolution. It is *not* "an AI that decides chargebacks":
machine learning is used only to *understand* (classify text, verify images), while a
deterministic, configurable rule engine *decides*, and humans handle uncertainty.

> **IMPORTANT** — Positioning: *"ML for understanding. Rules for deciding. Humans for uncertainty."*

### 1.2 The problem it solves

The traditional card-network dispute process is slow (industry figures of 30–45 days),
opaque (neither party sees the evidence or reasoning), and inconsistent (analysts under
time pressure reach different outcomes on identical cases). Each manual handoff costs
analyst time and erodes trust for both card members and merchants. See Section 2.

### 1.3 Why automated dispute resolution is useful

By auto-gathering structured evidence *before* asking either party for anything, scoring
every item independently, and applying transparent category-specific weights, the system
compresses clear-cut cases from weeks to minutes while escalating genuinely ambiguous or
suspicious cases to humans. The synthetic evaluation set shows the engine is
**escalation-first by design**: it automates only when evidence is clear.

### 1.4 Users

| User | Role | Sees |
|---|---|---|
| **Card Member** | the consumer filing a dispute | their own disputes, decisions, refunds, plain-language "why" |
| **Merchant** | the business being disputed | only their own disputes, evidence requested, representment |
| **Analyst** | internal operations | the complete overview, 360° case workspace, overrides, fairness checks |

Role isolation is enforced **server-side** (Section 12; see `docs/SECURITY.md`).

### 1.5 What the system does end-to-end

Intake → classify (internal taxonomy) → map to network reason code → map required evidence →
collect evidence → analyse images (Stage A/B) → score evidence → integrity check →
fair-weighted decision → rule-grounded explanation → action → persist + audit. (Section 5.)

### 1.6 What makes it different from a rule-based dashboard

* Two-sided, symmetric design (merchant has equal standing and a real rebuttal window).
* Separation of concerns: classification, mapping, collection, scoring, integrity and
  reasoning are independent layers; network rule changes are config-only.
* A dedicated **Dispute Integrity** engine that is advisory-only and *never* auto-denies.
* Transparent **burden of proof** on every case.
* **Evidence-first**: auto-gathers structured evidence before prompting either party.

### 1.7 Major capabilities [IMPLEMENTED]

10-stage live pipeline (SSE), 36-type zero-shot classification, network reason-code mapping,
config-driven evidence matrix, deterministic evidence scoring, image verification + damage
assessment, advisory integrity engine, fair-weighted decision with 5 outcomes, constrained
explanations, role-based data isolation, PII masking, encrypted receipt uploads, role-scoped
CSV/JSON reports, audit trail, counterfactual fairness check, analyst override + feedback loop.

### 1.8 Current MVP scope [MVP]

Single FastAPI app + SQLite + React SPA; demo identity selectors instead of real auth;
Fernet encryption-at-rest with a locally supplied key; CSV reports.

### 1.9 Current limitations

See Section 35 (Limitations) and `docs/LIMITATIONS.md`.

### 1.10 Future scalability direction [FUTURE]

PostgreSQL + Neo4j + Kafka, JWT/session auth, managed KMS/S3 storage, GPU inference pool.
See Section 26 and `docs/ARCHITECTURE.md`.

### 1.11 At-a-glance architecture

```mermaid
flowchart TD
    U1[Card Member] --> FE[React SPA]
    U2[Merchant] --> FE
    U3[Analyst] --> FE
    FE --> API[FastAPI API layer]
    API --> AC[Access Context / demo identity]
    AC --> SVC[Dispute services: store / actions / reports]
    SVC --> DB[(SQLite)]
    SVC --> PIPE[10-stage pipeline]
    PIPE --> NLP[Classification spaCy + BART-MNLI or fallback]
    PIPE --> VIS[Image analysis CLIP/BLIP VQA Base or mock]
    PIPE --> DEC[Decision engine + integrity]
    DEC --> EXP[Explanation + audit]
    SVC --> SEC[Encrypted evidence store]
```
*Figure 1.1 — At-a-glance architecture (matches `backend/app` structure; see Part 2, Figure 2.1 for detail).*

---

## Section 2 — Problem Statement & Motivation

| Motivation | Implemented feature that addresses it |
|---|---|
| Manual processing is slow | 10-stage automated pipeline (Section 5) |
| Evidence collection is manual | Auto evidence mapping + collection (Section 8) |
| Classification is inconsistent | Zero-shot BART-MNLI + deterministic fallback (Section 7) |
| Merchant response windows are opaque | Response deadlines + recalculation on response (Part 5) |
| Fairness / consistency | Burden of proof, capped merchant history, cost-asymmetry, counterfactual check (Section 10, Part 3) |
| Explainability | Rule-grounded constrained explanations (Section 11) |
| Auditability | Immutable audit trail on every material action (Section 33) |
| Privacy/security | Role isolation, PII masking, encryption-at-rest (Part 3) |

---

## Section 5 — End-to-End Dispute Lifecycle

Implemented in `backend/app/services/pipeline.py` (`run_pipeline_sync`, `stream_events`).
Each stage: runs a real engine → persists → writes an audit event → emits an SSE event.

```mermaid
flowchart TD
    A[Input dispute] --> B[01 Classification]
    B --> C[02 Network mapping]
    C --> D[03 Evidence mapping]
    D --> E[04 Evidence collection]
    E --> F[05 Image analysis]
    F --> G[06 Evidence scoring]
    G --> H[07 Dispute integrity]
    H --> I[08 Fair-weighted decision]
    I --> J[09 Explanation]
    J --> K[10 Action + persist]
    K --> L[Audit / state]
```
*Figure 1.2 — End-to-end lifecycle.*

Per-stage detail (code = module; storage = `disputes`/`evidence` columns; failure = exception → SSE `error`):

| # | Stage | Code | Model/rules | Output stored | Deterministic? | UI surface |
|---|---|---|---|---|---|---|
| 01 | Classification | `engines/classifier.py` | spaCy + BART-MNLI or DeterministicClassifier | `internal_type`, `classification_confidence` | model (real) / deterministic (demo) | pipeline row + workspace |
| 02 | Network mapping | `engines/network_mapping.py` | supplied YAML mapping | `reason_code`, `network` | deterministic | pipeline row |
| 03 | Evidence mapping | `engines/evidence_engine.required_for` | `configuration/evidence_rules.yaml` | (none) | deterministic | requirement count |
| 04 | Evidence collection | `engines/evidence_engine.collect` | requirement vs repository | status `EVIDENCE_GATHERED` | deterministic | completeness % |
| 05 | Image analysis | `engines/vision_engine.py` | CLIP / BLIP VQA Base or mocks | `evidence.ai_analysis_json` | model / mock | evidence viewer |
| 06 | Evidence scoring | `engines/scoring.py` | BASE_RELIABILITY + image strength | `evidence.strength/band` | deterministic | badges |
| 07 | Integrity | `engines/integrity.py` | weighted behavioural signals | `integrity_score/flag` | deterministic | integrity panel |
| 08 | Decision | `engines/decision.py` | category weights + thresholds | `decision_score/action/confidence` | deterministic | decision panel |
| 09 | Explanation | `engines/reasoning.py` | rule KB + contributions | `explanation`, `explanation_facts` | deterministic | explanation |
| 10 | Action | `services/pipeline.py` | status map | `status`, `decisions`, `refunds` | deterministic | verdict banner |

---

## Section 22 — User Journeys

### 22.1 Card Member
```mermaid
flowchart LR
    A[Select identity] --> B[View own disputes] --> C[Open dispute] --> D[View evidence count]
    D --> E[View decision] --> F[Understand why] --> G[Export my report]
```
*Figure 1.3 — Card member journey (all steps implemented; see Part 5).*

### 22.2 Merchant
```mermaid
flowchart LR
    A[Select merchant] --> B[Own disputes] --> C[Open case] --> D[Review requested evidence]
    D --> E[Upload encrypted receipt] --> F[Submit response] --> G[Track recalc] --> H[Export report]
```
*Figure 1.4 — Merchant journey.*

### 22.3 Analyst
```mermaid
flowchart LR
    A[Dashboard] --> B[All disputes] --> C[Inspect case] --> D[Review evidence + AI] --> E[Run AI Resolution]
    E --> F[Counterfactual] --> G[Override] --> H[Export report]
```
*Figure 1.5 — Analyst journey.*

---

## Section 23 — Demo Mode

* **Synthetic data**: `scripts/generate_synthetic.py` (seed 42) builds 10,000 evaluation
  disputes; `data/curated_cases.json` provides 8 hand-built demo scenarios. **[IMPLEMENTED]**
* **Demo identity selectors**: `frontend/src/identity.ts` stores role + id in localStorage;
  `api.ts` appends them to every request. **[MVP]** (stands in for JWT).
* **Scenarios scale**: the Demo page renders whatever `/api/demo/cases` returns (currently 8);
  nothing is hard-coded to a count, so 20/1,000+ works without code change. **[IMPLEMENTED]**
* **Demo vs production auth**: demo = query-param identity; production = JWT/session parsed in
  `access.resolve_actor()` only. **[FUTURE]**

---

## Section 24 — Testing

`tests/` contains **64 tests** across 10 files (verified by running `pytest tests -q`):

| File | Count | Verifies |
|---|---|---|
| test_api_smoke.py | 15 | API surface, pipeline SSE, override, counterfactual, feedback |
| test_burden.py | 3 | burden-of-proof per category |
| test_classification.py | 7 | taxonomy output, dropdown validation, gate |
| test_decision.py | 6 | threshold bands, weights, refund |
| test_evidence_mapping.py | 3 | requirements + completeness |
| test_integrity.py | 3 | advisory-only, never-deny |
| test_scoring.py | 5 | deterministic anchors (0.90/0.60/0.35, image 0.78) |
| test_security.py | 12 | role isolation, IDOR, PII, encryption, reports |
| test_state_and_isolation.py | 4 | state transitions, ground-truth isolation |
| test_taxonomy_mapping.py | 6 | mapping, one-to-many, normalization |

```mermaid
flowchart TD
    E2E[E2E: run_e2e.py] --> INT[Integration: test_api_smoke / test_security]
    INT --> UNIT[Unit: engines + scoring + decision + integrity]
```
*Figure 1.6 — Testing pyramid.*

---

## Section 30 — Complete Data Flow

```mermaid
flowchart TD
    U[User] --> FE[Frontend] --> API[API] --> AC[Auth/Role Context]
    AC --> CS[Case service] --> CL[Classification] --> NM[Network Mapping]
    NM --> EM[Evidence Mapping] --> EC[Evidence Collection] --> IA[Image Analysis]
    IA --> ES[Evidence Scoring] --> IN[Integrity] --> FD[Fair Decision] --> EX[Explanation]
    EX --> AC2[Action] --> DB[Database/Audit] --> RP[Report] --> UI[UI]
```
*Figure 1.7 — Complete data flow; every box maps to a real module.*

---

## Section 32 — Error Handling

| Error | Where | Behaviour |
|---|---|---|
| Invalid role / missing id | `access.resolve_actor` | 400 |
| Not owner of dispute | `access.ensure_can_view` | uniform 404 (no existence leak) |
| Analyst-only action by non-analyst | `access.ensure_analyst` | 403 |
| No encryption key | `evidence.upload` | 503 (refuses plaintext) |
| Bad base64 | `evidence.upload` | 400 |
| Model unavailable | factories | transparent DEMO fallback + mode badge |
| Missing critical evidence | `decision.run` | forces REQUEST_MORE_EVIDENCE / ESCALATE |
| Frontend empty state | portals | "No disputes for this merchant/card member." |

---

## Section 33 — Observability & Audit

Every material action writes an `audit_events` row (actor, action, entity, before/after JSON,
reason, UTC ts). After resolution, an analyst can reconstruct the full trace from
`GET /api/cases/{id}/audit`. `GET /api/system` reports AI mode, NLP backend, GPU info.
Pipeline stage timings are included in each SSE event (`elapsed_ms`). See Part 5 Figure for the
live audit trail UI.

**Example decision trace (real, synthetic case D-2026-07821):**

```
16:04:12 pipeline resolution_started            {"status": "MERCHANT_WINDOW"}
16:04:12 pipeline classification_completed      {"type": "QD-01", "confidence": 0.97}
16:04:12 pipeline network_mapping_completed     {"reason_code": "4553"}
16:04:13 pipeline evidence_mapping_completed    {"required": 6}
16:04:14 pipeline evidence_collection_completed {"available": 5, "missing": 1, "completeness": 83}
16:04:15 pipeline image_analysed                match=true (customer damage photograph)
16:04:16 pipeline evidence_scoring_completed    {"STRONG": 2, "MODERATE": 3, "WEAK": 1}
16:04:17 pipeline integrity_check_completed     {"suspicion": 0.09, "flag": false}
16:04:18 pipeline decision_calculated           {"score": 0.415, "action": "AUTO_APPROVE", "confidence": 0.809}
16:04:18 pipeline explanation_generated         {"rule": "AMEX-C32", "constrained": true}
16:04:19 pipeline action_issued                 {"action": "AUTO_APPROVE", "refund": 75000, "status": "DECIDED"}
```

---

## Section 34 — Design Decisions

| Decision | Alternatives | Why chosen | MVP benefit | Production trade-off |
|---|---|---|---|---|
| FastAPI | Flask, Django | async SSE, typed validation, auto OpenAPI | fast demo APIs | add auth/observability middleware |
| React SPA | Vue, server-render | rich 3-portal UX, recharts/lucide | polished demo | SSR/SEO not needed |
| SQLite | PostgreSQL | zero-setup, offline | instant demo | swap to PG (services are storage-agnostic) |
| Deterministic fallback | always-on models | offline + auditable | runs anywhere | real models optional |
| BART-MNLI | fine-tuned classifier | zero-shot, no training data | works day one | fine-tune later |
| CLIP / BLIP VQA Base | custom CV | cross-modal + VQA, local | credible image pipeline on 4 GB | GPU pool |
| Fernet | AES-GCM raw, KMS | standard authenticated encryption | simple + safe | move to KMS envelope |
| Demo selectors | JWT now | keeps MVP minimal | instant role demos | swap in resolve_actor |
| Server-side filtering | client hiding | security correctness | passes IDOR tests | keep |
| CSV reports | PDF/BI | minimal, dependency-free | quick win | add BI later |

---

## Section 35 — Limitations

* **MVP**: single process, in-memory config cache, no real auth, no rate limiting.
* **Security**: demo identity is trust-based (query params); a real attacker could spoof roles
  until JWT is introduced. Encryption key is a local env var (no rotation/KMS).
* **AI**: real models require torch/transformers + weights; DEMO mode is deterministic and
  must not be presented as neural inference.
* **Scalability**: SQLite single-writer; no queue/worker; evidence stored on local disk.
* **Data**: fully synthetic; no PII beyond synthetic masked fields.
* **Production gaps**: no monitoring/APM, no key rotation, no multi-tenant isolation.

---

## Section 36 — Future Roadmap

* **Phase 1 (current MVP)** — everything in this document. [IMPLEMENTED]
* **Phase 2** — JWT/session auth in `resolve_actor`; RBAC claims. [FUTURE]
* **Phase 3** — PostgreSQL, S3 + KMS envelope encryption, secret manager. [FUTURE]
* **Phase 4** — Kafka evidence workers, horizontal API scaling, Redis cache. [FUTURE]
* **Phase 5** — fine-tuned classifier, calibrated vision thresholds. [FUTURE]
* **Phase 6** — OpenTelemetry, dashboards, drift + fairness monitoring. [FUTURE]

---

## Section 37 — Glossary

| Term | Definition |
|---|---|
| Dispute | A card member's challenge to a transaction. |
| Card Member | The consumer (cardholder). |
| Merchant | The business that processed the transaction. |
| Analyst | Internal operator reviewing escalated cases. |
| Reason Code | Network-specific code (e.g. Amex 4553) for a dispute type. |
| Evidence | Any artefact (image/document/structured record) bearing on a dispute. |
| Evidence Score | strength/reliability/relevance grade (STRONG/MODERATE/WEAK). |
| BART / MNLI | Seq2seq model / Multi-Genre NLI used for zero-shot classification. |
| CLIP | Contrastive image-text model (product verification). |
| BLIP VQA Base | Visual-question-answering model (`Salesforce/blip-vqa-base`) for Stage-B damage VQA; replaced BLIP-2 OPT-2.7B. |
| VQA | Visual question answering. |
| PII | Personally identifiable information. |
| RBAC / ABAC | Role- / attribute-based access control. |
| BOLA/IDOR | Broken object-level authorization (accessing others' objects by id). |
| Fernet | Authenticated encryption scheme (AES-128-CBC + HMAC-SHA256). |
| SSE | Server-Sent Events (streaming pipeline updates). |
| Audit Event | Immutable record of a material action. |
| Demo Mode | deterministic inference; Real Mode = neural models. |
