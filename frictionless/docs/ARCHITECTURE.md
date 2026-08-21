# Frictionless — Architecture Deep Dive (Part 2)

Covers: system architecture (Sec. 3), repository tour (Sec. 4), database model (Sec. 16),
state machine (Sec. 17), scalability (Sec. 26). All descriptions verified against the source.

---

## Section 3 — System Architecture

### 3.1 Layered flow

```mermaid
flowchart TD
    subgraph FE["Frontend (React SPA, Vite)"]
        P1[Landing] P2[Analyst Dashboard] P3[Case Workspace] P4[Merchant Portal]
        P5[Card Member Portal] P6[Demo Page]
    end
    subgraph API["FastAPI API layer (routers/)"]
        R1[cases] R2[evidence] R3[merchant] R4[analyst] R5[reports] R6[analytics]
        R7[identities] R8[health/meta] R9[pipeline SSE]
    end
    AC[access.py — Actor / scoping / ownership]
    subgraph SVC["Services"]
        S1[store] S2[pipeline] S3[actions] S4[audit] S5[crypto] S6[pii]
    end
    subgraph ENG["Engines (pure logic)"]
        E1[classifier] E2[network_mapping] E3[evidence_engine] E4[scoring]
        E5[integrity] E6[decision] E7[reasoning] E8[burden] E9[fairness] E10[vision_engine]
    end
    subgraph MOD["Model adapters (models/)"]
        M1[BARTMNLIClassifier] M2[DeterministicClassifier] M3[CLIPVisionModel]
        M4[MockVisionModel] M5[BLIPVQA] M6[MockDamage] M7[nlp_preprocess spaCy]
    end
    DB[(SQLite file)]
    SEC[(data/secure_evidence *.enc)]

    FE --> API
    API --> AC --> SVC
    SVC --> ENG
    E1 --> MOD
    E10 --> MOD
    SVC --> DB
    S5 --> SEC
    API --> FE
```
*Figure 2.1 — Detailed architecture (all boxes exist in `backend/app` and `frontend/src`).*

### 3.2 Component responsibilities

* **Routers** translate HTTP ↔ services; declare the `Actor` dependency; map domain errors
  to 400/403/404/503. They contain no scoring logic.
* **access.py** is the single authorization seam (see Part 3).
* **store.py** assembles the case bundle and applies SQL scoping + PII projection.
* **pipeline.py** orchestrates the 10 stages; writes audit + SSE.
* **actions.py** implements merchant response recalculation and analyst overrides.
* **engines/** are pure functions over dicts — trivially unit-testable and storage-agnostic.
* **models/** hold the adapter interfaces; factories choose REAL vs DEMO. Resolution is
  **per model/stage**: BART, CLIP (Stage A) and BLIP VQA Base (Stage B) each load independently
  and fall back to their deterministic mock on failure, so one failure never disables another
  (`models/vision/factory.py::_try_clip/_try_blip_vqa`). The loaded state is reported honestly by
  `/api/system` and the UI. On the RTX 3050 Ti (4 GB): BART REAL, CLIP REAL, BLIP VQA REAL
  (BLIP VQA Base replaced the too-large BLIP-2 OPT-2.7B).

### 3.3 How data moves

1. SPA issues requests with identity query params (`identity.ts` → `api.ts`).
2. `resolve_actor` builds the `Actor`; `scope_clauses` restricts SQL; `ensure_can_view`
   guards single objects.
3. Reads return projected bundles; writes (response/upload/override) re-validate ownership.
4. The pipeline mutates `disputes`/`evidence`, inserts `decisions`/`refunds`, appends
   `audit_events`, and streams stage events over SSE.

---

### 3.4 Grounding and retrieval (added in 1.3)

Two additive subsystems. Neither changes the decision logic, thresholds,
taxonomy or synthetic dataset; both degrade to the previous behaviour when
their artefacts are absent, and both report which state they are in.

```
GROUNDING (Stage B)                    RETRIEVAL (Layer 7)

real damage datasets                   data/rules_corpus/*.json
  |  download_grounding_data.py        configuration/{rules_kb,evidence_rules,taxonomy}.yaml
  v                                      |  build_rule_index.py
dataset_grounding/train|val|holdout      v
  |  prepare_vqa_dataset.py            FAISS index (all-MiniLM-L6-v2, 81 docs)
  v                                      |
data/vqa_damage/*.jsonl                  |  retriever.py
  |  finetune_blip_vqa.py                |    1. hard config filter (network + type)
  |  train_damage_head.py                |    2. dense rerank
  v                                      v
artifacts/{blip_vqa_damage, damage_head.joblib}   supporting citations
  |                                      |
  v                                      v
factory.py picks the best available    reasoning.explain() attaches them beside
adapter and reports provenance         the DETERMINISTIC primary citation
```

**The invariants that make this safe to demo.** Retrieval never chooses the
governing rule — that stays a config lookup, so an embedding cannot alter an
outcome. Grounding never decides — it raises one evidence item's strength by
0.05 and nothing more. And neither ever claims more than happened:
`DamageAssessment.provenance.mode` and `system_info.retrieval_backend.available`
are the source of truth the UI renders.

**Stage B adapter resolution order** (`models/vision/factory.py`), best first:
`GroundedDamageAssessmentModel` (calibrated CLIP head + BLIP describer) →
`BLIPVQADamageAssessmentModel` (grounded if a checkpoint exists, else
zero-shot) → `MockDamageAssessmentModel` (DEMO). Each step down is a real
capability loss, so each is reported rather than hidden.

## Section 4 — Repository / Codebase Tour

```
frictionless/
├── backend/app/
│   ├── main.py            app factory, router registration, SPA + asset mounts, index migration  [infra]
│   ├── config.py          paths, AI_MODE, .env loader, SECURE_EVIDENCE_DIR, YAML config caches    [infra]
│   ├── db.py              SQLite schema, connect/q/q1, ensure_indexes, jdumps/jloads              [infra]
│   ├── system_info.py     GPU detection (torch/nvidia-smi), resolve_ai_mode                        [infra]
│   ├── routers/           cases, evidence, merchant, analyst, reports, analytics,
│   │                      identities, health, meta, pipeline (SSE)                                 [api]
│   ├── services/          access, store, pipeline, actions, audit, crypto, pii                    [core]
│   ├── engines/           classifier, network_mapping, evidence_engine, scoring,
│   │                      integrity, decision, reasoning, burden, fairness, vision_engine          [core]
│   └── models/            classification/{base,bart_mnli,deterministic,factory},
│                          vision/{base,clip_model,blip_vqa_model,mock,factory}, nlp_preprocess      [ml]
├── frontend/src/          App routes, pages/*, components/* (nav, pipeline, viewer, shared),
│                          api.ts, identity.ts, styles.css                                          [ui]
├── configuration/         taxonomy.yaml, network_mapping.yaml, evidence_rules.yaml,
│                          decision.yaml, rules_kb.yaml                                             [config]
├── data/                  curated_cases.json, amex_disputes.db (generated), secure_evidence/       [data]
├── demo_assets/           evidence_images/*.jpg, evidence_documents/*.svg                          [data]
├── scripts/               build_db, generate_synthetic, validate_data, run_e2e, run_evaluation,
│                          tune_cases, make_doc_svgs, capture_screenshots, *.ps1                    [tooling]
├── validation/            data_quality_report.json, taxonomy_validation_report.md                  [qa]
├── evaluation/            results.json                                                             [qa]
├── tests/                 10 test files, 64 tests                                                  [qa]
└── docs/                  this documentation set                                                   [docs]
```

### 4.1 Key functions (representative excerpts)

`services/access.py` — the authorization seam:

```python
def scope_clauses(actor, alias="d"):            # SQL filter, one place only
    if actor.is_analyst:    return [], []
    if actor.is_merchant:   return [f"{alias}.merchant_id = ?"], [actor.merchant_id]
    return [f"{alias}.card_member_id = ?"], [actor.card_member_id]

def ensure_can_view(dispute, actor):            # uniform 404 — no existence leak
    if dispute is None: raise HTTPException(404, "case not found")
    ...
```

`engines/decision.py` — weighted scoring (see Section 10 in Part 1 for the math summary and
Part 3/this doc for full formulas):

```python
for dim, weight in weights.items():             # per-category weights from decision.yaml
    s, note = signals[dim]
    score += weight * s                         # signal ∈ [-1, +1]
action = action_for_score(score, thresholds)    # band table, configurable
```

`services/pipeline.py` — every stage persists + audits before streaming (excerpt in Part 1 §5).

`services/crypto.py` — Fernet from env; refuses plaintext when unconfigured:

```python
def encrypt_bytes(data):
    f = _fernet()
    if f is None: raise RuntimeError("EVIDENCE_ENCRYPTION_KEY is not configured; refusing to store plaintext")
    return f.encrypt(data)
```

---

## Section 16 — Database / Data Model

### 16.1 Tables (all exist in `db.py` SCHEMA)

| Table | Purpose | Key fields |
|---|---|---|
| card_members | consumers | id, name, member_since, city, email_masked |
| merchants | businesses | id, name, category, dispute_rate, response_rate |
| products | catalogue | id, merchant_id, name, sku, price_inr, listing_image |
| transactions | charges | id, card_member_id, merchant_id, product_id, amount_inr, txn_ts, auth_code |
| shipments | delivery proof | id, transaction_id, carrier, tracking_no, status, gps_near_address, signed |
| policies | merchant policies | id, merchant_id, supports_claim, window_days |
| disputes | core case | id, case_no, card_member_id, merchant_id, internal_type, reason_code, status, decision_score/action/confidence, explanation(_facts), integrity_*, ctx_json, curated, demo_key |
| evidence | artefacts | id, dispute_id, item, kind(image/document/structured/upload), source, asset_path, data_json, verified, strength, band, ai_analysis_json |
| merchant_responses | representments | id, dispute_id, statement, evidence_added_json |
| decisions | decision history | id, dispute_id, score, confidence, action, origin |
| analyst_actions | overrides | id, dispute_id, analyst, action_taken, original_action, new_action, reason |
| feedback | learning loop | id, dispute_id, ai_action, analyst_action, agreement |
| audit_events | immutable trail | id, ts, actor, action, entity_type, entity_id, before/after_json, reason |
| refunds | refund records | id, dispute_id, amount_inr, status |
| internal_dispute_types | 36-type taxonomy | code, label, category |
| network_reason_codes | Amex codes | network, code, label |
| network_mappings | supplied mapping | network, internal_code, reason_codes_json, discrepancy |
| evidence_rules | requirement matrix | type_code, item, kind, source, critical |
| ground_truth | evaluation-only labels | dispute_id, true_type, fair_outcome (never read by engines) |

### 16.2 ER diagram

```mermaid
erDiagram
    card_members ||--o{ disputes : files
    merchants ||--o{ disputes : disputed
    merchants ||--o{ products : sells
    products ||--o{ transactions : for
    card_members ||--o{ transactions : makes
    transactions ||--o| shipments : delivered_by
    disputes ||--o{ evidence : supported_by
    disputes ||--o{ merchant_responses : receives
    disputes ||--o{ decisions : results_in
    disputes ||--o{ analyst_actions : overridden_by
    disputes ||--o{ feedback : trains
    disputes ||--o{ refunds : refunds
    disputes ||--o{ audit_events : audited_by
    internal_dispute_types ||--o{ network_mappings : maps_to
    network_mappings }o--|| network_reason_codes : references
```
*Figure 2.2 — ER diagram (simplified to implemented tables).*

### 16.3 Indexes and why they matter

`idx_disputes_merchant(merchant_id)` and `idx_disputes_card_member(card_member_id)` back the
role-scoped list/report queries, keeping them O(log n) as the dataset grows 8 → 10,000+.
`idx_disputes_status`, `idx_evidence_dispute`, `idx_audit_entity` back dashboard, bundle and
trail queries. Added idempotently via `db.ensure_indexes()` at startup (migrates old DBs).

---

## Section 17 — State Machine / Workflow

States (from `pipeline.py` STATUS_AFTER_ACTION + intake + analyst actions):

| State | Entered by | Meaning |
|---|---|---|
| FILED | intake API | dispute created |
| MERCHANT_WINDOW | seeded curated data | awaiting merchant |
| CLASSIFIED | stage 01 | internal type assigned |
| EVIDENCE_GATHERED | stage 04 | collection complete |
| DECIDED | stage 10 (AUTO_APPROVE/AUTO_DENY/REPRESENT) | automated outcome |
| REQUESTED_EVIDENCE | stage 10 | more evidence needed |
| ESCALATED | stage 10 or integrity flag | human review |
| RESOLVED | analyst action | final human outcome |

```mermaid
stateDiagram-v2
    [*] --> FILED
    [*] --> MERCHANT_WINDOW
    FILED --> CLASSIFIED
    MERCHANT_WINDOW --> CLASSIFIED
    CLASSIFIED --> EVIDENCE_GATHERED
    EVIDENCE_GATHERED --> DECIDED
    EVIDENCE_GATHERED --> REQUESTED_EVIDENCE
    EVIDENCE_GATHERED --> ESCALATED
    REQUESTED_EVIDENCE --> DECIDED
    REQUESTED_EVIDENCE --> ESCALATED
    REQUESTED_EVIDENCE --> RESOLVED
    ESCALATED --> RESOLVED
    DECIDED --> RESOLVED
```
*Figure 2.3 — State machine (transition table asserted in `tests/test_state_and_isolation.py`).*

Triggers: AI pipeline drives FILED/MERCHANT_WINDOW → … → DECIDED/REQUESTED/ESCALATED;
merchant response triggers recalculation (may change action); analyst actions finalize to
RESOLVED. Integrity flags convert automated outcomes into ESCALATED (never DENIED).

---

## Section 26 — Scalability

### CURRENT IMPLEMENTATION
* **Indexes** on merchant_id/card_member_id/status/evidence/audit (16.3).
* **Server-side SQL filtering** (no client-side global downloads).
* **Shared SQLite** single file; WAL mode; `LIMIT 400` on list queries.
* **Deterministic engines** are pure CPU functions (~ms per decision).
* **No caching layer**; config cached in memory after first YAML read.
* **Async SSE** streams pipeline results without blocking other requests.
* **Evidence storage**: static demo assets + encrypted uploads on local disk.

### FUTURE SCALABILITY PLAN [FUTURE]
* PostgreSQL (writes) + read replicas; Neo4j for relationship signals.
* Kafka for async evidence gathering; worker pools for vision inference.
* S3 object storage + KMS envelope encryption; CDN for static demo assets.
* Horizontal FastAPI replicas behind a load balancer; Redis for config/session cache.
* Pagination on list/report endpoints beyond current LIMIT. [PRODUCTION RECOMMENDATION]
