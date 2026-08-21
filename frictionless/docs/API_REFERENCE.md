# Frictionless — API Reference (Part 4)

Base URL (local): `http://127.0.0.1:8000`. Interactive docs: `/docs` (Swagger), `/redoc`.
Source of truth: live OpenAPI spec (`/openapi.json`) — 28 endpoints.

**Identity parameters (all role-aware endpoints):** `role=analyst|merchant|card_member`
(default `analyst`), plus `merchant_id` (required for `role=merchant`) or `card_member_id`
(required for `role=card_member`). Missing/invalid → 400. Not owner → uniform **404**.

---

## Group: Cases

### `GET /api/cases`
List disputes, scoped server-side. Params: `portal`, `curated`, identity.
Response: `{count, cases[], role, synthetic_data}`. Example (merchant):
```json
{"count": 1, "role": "merchant", "cases": [{"id":"D-…","case_no":"D-2026-07821",
 "merchant_id":"M-2001","customer_name":"R•••• S•••••","amount_inr":75000}]}
```

### `GET /api/cases/{case_id}`
Full bundle (dispute, card_member [projected], merchant, transaction, product, shipment,
policy, evidence[], merchant_responses[], decisions[], analyst_overrides[], audit_trail[]).
Errors: 404 unknown or not-owned.

### `GET /api/cases/by-demo/{demo_key}`
Resolve curated demo key → bundle (ownership still enforced). 404 otherwise.

### `POST /api/disputes`
Intake. Body: `{description, dropdown_selection, amount_inr, customer_name?, merchant_name?, product_name?}`.
Response: `{id, status:"FILED", quick_classification_hint, hint_confidence}`. Errors: 400 non-positive amount.

### `GET /api/cases/{case_id}/resolve/stream`  (SSE)
Runs the 10-stage pipeline; events `start`, `stage` (×10), `complete`. Each `stage` payload:
`{seq, stage, title, detail, result, elapsed_ms}`. Errors: stream `error` event on failure.
The `image_analysis` stage `detail` reports per-stage model status, e.g.
`"3 image(s) analysed - Stage A · Product Verification — REAL · CLIP ViT-L/14 | Stage B ·
Damage Assessment — DEMO · MockDamageAssessmentModel"` (values reflect the actual runtime).

### `GET /api/cases/{case_id}/audit`
Audit trail. Ownership enforced. Response: `{events[]}`.

### `POST /api/cases/{case_id}/merchant-response`
Body: `{statement, evidence:[{item,kind,title,asset_path?,data?}]}`. Ownership enforced.
Response: `{response_id, evidence_added[], recalculation:{score,action,confidence,before}}`.
Errors: 400 empty statement; 404 unknown/not-owned.

### `POST /api/cases/{case_id}/analyst-action`  (analyst only)
Body: `{analyst?, action: accept|modify|override|request_more_evidence|escalate, new_action?, reason?}`.
Errors: 403 non-analyst; 400 invalid action or missing reason/new_action for modify/override;
409 modify/override with no prior AI decision.

### `POST /api/cases/{case_id}/counterfactual`  (analyst only)
Response: `{original, counterfactual, swapped_attributes, invariant, verdict, policy}`.
409 if not yet classified.

### `GET /api/demo/cases`
Curated scenarios (data-driven; not a fixed count). Response: `{count, cases[]}`.

---

## Group: Evidence

### `GET /api/evidence/{evidence_id}`
Detail incl. `data`, `ai_analysis`, `case`. Ownership enforced via parent dispute. 404 otherwise.

### `POST /api/evidence/upload`
Body: `{dispute_id, filename, content_b64, title?, item?}`. Response:
`{id, stored:"encrypted-at-rest", algorithm:"Fernet (AES-128-CBC + HMAC-SHA256)", size_bytes}`.
Errors: 404 not-owned; 400 bad base64/empty; 503 no encryption key.

### `GET /api/evidence/{evidence_id}/download`
Decrypt + stream (`application/octet-stream`). 404 for non-upload kinds / not-owned.

---

## Group: Merchant / Analyst / Feedback

Covered above (`merchant-response`, `analyst-action`, `counterfactual`) plus:

### `GET /api/feedback`  (analyst only)
`{records[], total, agreement_rate, note}` — AI recommendation vs analyst final.

---

## Group: Reports

### `GET /api/reports/summary`
Scoped metrics: `{role, merchant_id?, card_member_id?, total_disputes, total_amount_inr,
total_refunds_inr, pending, resolved, auto_approved, escalated_human_review, outcomes[],
by_dispute_type[], by_reason_code[]}`.

### `GET /api/reports/disputes.csv`
CSV attachment; columns: `case_no, filed_at, internal_type, reason_code, network, status,
decision_action, amount_at_risk, refund_amount, decision_confidence, merchant_name, customer_ref`
(customer masked for all roles).

---

## Group: Analytics (analyst-oriented; global)

* `GET /api/analytics/summary` — command-center KPIs.
* `GET /api/analytics/distributions` — `by_action, by_category, by_type, confidence_hist,
  integrity, integrity_suspicion_hist, completeness_hist, resolution_time`.
* `GET /api/analytics/trend` — daily filed vs auto (30 days).

---

## Group: Identity (demo selectors)

* `GET /api/identities/merchants` → `{count, merchants:[{id,name,dispute_count}]}`.
* `GET /api/identities/card-members` → `{count, card_members:[{id,name,dispute_count}]}`.

> **MVP NOTE** — these directories exist only to power the demo selectors; a production
> deployment would remove them and derive identity from the authenticated token.

---

## Group: System / Meta

* `GET /api/health` → `{status:"ok", product, tagline, synthetic_data:true, offline_first:true}`.
* `GET /api/system` → honest per-stage AI state. `ai` includes `requested_mode`,
  `effective_mode`, `classification_backend`, `vision_backend` (a per-stage string derived from
  the **loaded** factory state, e.g. `"Stage A: CLIP ViT-L/14 (real) + Stage B:
  MockDamageAssessmentModel (demo)"`), `vision_stages.{A,B}.{name,model,mode}`, `torch_installed`,
  `transformers_installed`, `gpu.{cuda_available,gpu_name,vram_gb,source}`, `offline_first`,
  `external_api_dependency`. `vision` mirrors the per-stage `product_verification`/`damage_assessment`
  `{model,mode}` plus legacy flat fields. A stage is reported `real` **only** if that model loaded.
* `GET /api/taxonomy` → 36 internal types (6 categories).
* `GET /api/network-codes` → Amex reason-code catalogue.
* `GET /api/mapping` → supplied mapping + loaded rows.
* `GET /api/validation/taxonomy-report` → markdown discrepancy report.
* `GET /api/validation/data-quality` → data-quality JSON (9 checks).
