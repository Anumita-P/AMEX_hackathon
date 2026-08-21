# API Reference

Base URL: `http://127.0.0.1:8000` · All responses JSON unless noted · Interactive docs: `/docs` (Swagger), `/redoc`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | liveness + product meta |
| GET | `/api/system` | AI mode, model backends, GPU/CUDA, NLP backend |
| GET | `/api/cases?portal=&curated=` | list cases |
| GET | `/api/cases/{id}` | full case bundle (dispute, parties, txn, evidence, decisions, audit) |
| GET | `/api/demo/cases` | the 8 curated demo scenarios |
| POST | `/api/disputes` | dispute intake (creates case + synthetic transaction) |
| GET | `/api/cases/{id}/resolve/stream` | **SSE** live 10-stage pipeline |
| GET | `/api/evidence/{id}` | evidence detail incl. AI analysis |
| POST | `/api/cases/{id}/merchant-response` | merchant representment → recalculation |
| POST | `/api/cases/{id}/analyst-action` | accept / modify / override (reason mandatory) |
| POST | `/api/cases/{id}/counterfactual` | fairness attribute-swap check |
| GET | `/api/cases/{id}/audit` | audit trail |
| GET | `/api/feedback?limit=` | learning loop: AI recommendation vs analyst final |
| GET | `/api/analytics/summary` | KPIs over the synthetic dataset |
| GET | `/api/analytics/distributions` | action / category / confidence / completeness / integrity / time |
| GET | `/api/analytics/trend` | daily filed vs auto-resolved |
| GET | `/api/taxonomy` | 36-type internal taxonomy |
| GET | `/api/network-codes` | Amex reason code catalogue |
| GET | `/api/mapping` | supplied mapping + loaded rows |
| GET | `/api/validation/taxonomy-report` | taxonomy validation report (markdown) |
| GET | `/api/validation/data-quality` | data quality report (JSON) |

---

### GET /api/system
```json
{
  "ai": {
    "requested_mode": "auto", "effective_mode": "demo",
    "classification_backend": "DeterministicClassifier (DEMO)",
    "vision_backend": "MockVisionModel (DEMO inference)",
    "torch_installed": false, "transformers_installed": false,
    "gpu": { "cuda_available": false, "gpu_name": null, "vram_gb": null },
    "offline_first": true, "external_api_dependency": false
  },
  "nlp_backend": "regex-fallback"
}
```

### GET /api/cases/{id} (case bundle)
```json
{
  "dispute": { "id": "D-…", "case_no": "D-2026-07821", "status": "MERCHANT_WINDOW",
    "internal_type": null, "reason_code": null, "decision_action": null, "…": "…" },
  "card_member": { "name": "Rahul Sharma", "…": "…" },
  "merchant": { "name": "ElectroMart", "dispute_rate": 2.1 },
  "transaction": { "amount_inr": 75000, "auth_code": "AUTH-771201" },
  "product": { "name": "Laptop Pro X (14-inch)", "listing_image": "/assets/…/ev_laptop_listing.jpg" },
  "evidence": [ { "id": "EV-…", "item": "customer_damage_photo", "kind": "image",
                  "asset_path": "/assets/…/ev_laptop_damage.jpg", "verified": 1,
                  "strength": null, "ai_analysis": null } ],
  "merchant_responses": [], "decisions": [], "analyst_overrides": [], "audit_trail": []
}
```

### GET /api/cases/{id}/resolve/stream  (SSE)
Named events: `start`, `stage` (×10), `complete`.
```
event: stage
data: {"seq":1,"stage":"classification","title":"Classification",
       "detail":"QD-01 - Damaged goods received",
       "result":{"type_code":"QD-01","confidence":0.97,"mode":"demo","…":"…"},
       "elapsed_ms":3.1}
…
event: complete
data: {"action":"AUTO_APPROVE","score":0.415,"confidence":0.81,
       "refund_amount":75000,"internal_type":"QD-01","reason_code":"4553"}
```

### POST /api/disputes
```json
// request
{ "description": "The earbuds arrived with a cracked charging case.",
  "dropdown_selection": "Damaged / quality issue", "amount_inr": 6500,
  "customer_name": "…", "merchant_name": "…", "product_name": "…" }
// response
{ "id": "D-N…", "status": "FILED", "quick_classification_hint": "QD-01", "hint_confidence": 0.9 }
```

### POST /api/cases/{id}/merchant-response
```json
// request
{ "statement": "Pre-shipment QC confirms the screen was intact.",
  "evidence": [ { "item": "merchant_qc_record", "kind": "document",
                  "title": "Pre-shipment QC record",
                  "asset_path": "/assets/evidence_documents/doc_qc_checklist.svg" } ] }
// response
{ "response_id": "MR-…", "evidence_added": ["EV-…"],
  "recalculation": { "score": 0.23, "action": "REQUEST_MORE_EVIDENCE",
                     "confidence": 0.62, "before": { "action": "AUTO_APPROVE" } } }
```

### POST /api/cases/{id}/analyst-action
```json
// request — reason is REQUIRED for modify/override (else 400)
{ "analyst": "analyst.demo", "action": "override",
  "new_action": "AUTO_APPROVE", "reason": "Offline inspection confirmed damage." }
// response
{ "original_action": "ESCALATE_TO_ANALYST", "final_action": "AUTO_APPROVE",
  "analyst": "analyst.demo", "logged": true }
```

### POST /api/cases/{id}/counterfactual
```json
{ "original": { "action": "AUTO_APPROVE", "score": 0.415, "confidence": 0.81 },
  "counterfactual": { "action": "AUTO_APPROVE", "score": 0.415, "confidence": 0.81 },
  "swapped_attributes": ["customer_name", "customer_city", "customer_gender_label"],
  "invariant": true, "verdict": "Decision invariant - protected attributes are not decision features (FAIR-01)." }
```

### GET /api/feedback
```json
{ "records": [ { "case_no": "D-2026-07881", "ai_action": "ESCALATE_TO_ANALYST",
                 "analyst_action": "AUTO_APPROVE", "agreement": 0,
                 "analyst": "analyst.demo", "reason": "…" } ],
  "total": 1, "agreement_rate": 0.0,
  "note": "Each analyst decision is stored against the AI recommendation and feeds the learning loop." }
```

### GET /api/analytics/distributions (keys)
`by_action, by_category, by_type, confidence_hist, integrity,
integrity_suspicion_hist, completeness_hist, resolution_time`

### GET /api/analytics/summary
```json
{ "total_disputes": 10009, "auto_resolved": 1196, "auto_resolution_rate": 0.119,
  "escalated": 5871, "awaiting_merchant": 8, "amount_at_risk_inr": 112000000,
  "avg_resolution_minutes": 2111, "avg_confidence": 0.55, "integrity_flags": 585,
  "merchant_response_rate": 0.55, "analyst_agreement_rate": 1.0,
  "synthetic_data": true }
```

---

## Role-scoped endpoints (MVP security)

All list/detail/report/evidence endpoints accept an **identity** that the backend
uses to scope data. Today it is a demo selector (query params); later it can be a
JWT/session without touching the endpoints.

| Query param | Meaning |
|---|---|
| `role` | `analyst` (default, sees all) \| `merchant` \| `card_member` |
| `merchant_id` | required when `role=merchant` |
| `card_member_id` | required when `role=card_member` |

Ownership failures return a **uniform `404`** (no existence leak).

### GET /api/identities/merchants
Demo identity directory (populated from the data; scales to any dataset size).
```json
{ "count": 68, "merchants": [ { "id": "M-2001", "name": "ElectroMart", "dispute_count": 1 } ] }
```

### GET /api/identities/card-members
```json
{ "count": 258, "card_members": [ { "id": "CM-1001", "name": "Rahul Sharma", "dispute_count": 1 } ] }
```

### GET /api/cases?role=merchant&merchant_id=M-2001
Server-side filtered to that merchant only (never a hidden global list).

### GET /api/reports/summary?role=…&…
Metrics scoped to the actor (total, amount, pending, resolved, auto-approved,
escalated, outcomes, by type, by reason code).

### GET /api/reports/disputes.csv?role=…&…
CSV download scoped to the actor. Customer names masked in every export.

### POST /api/evidence/upload?role=…&…
```json
// request (base64 JSON - no extra deps)
{ "dispute_id": "D-…", "filename": "invoice.pdf", "content_b64": "<base64>",
  "title": "Receipt - invoice.pdf", "item": "uploaded_receipt" }
// response
{ "id": "EV-…", "stored": "encrypted-at-rest",
  "algorithm": "Fernet (AES-128-CBC + HMAC-SHA256)", "size_bytes": 1234 }
```
Returns `503` if `EVIDENCE_ENCRYPTION_KEY` is not configured (refuses plaintext).

### GET /api/evidence/{id}/download?role=…&…
Decrypts and streams an encrypted upload **after** role/ownership authorization.
Demo static assets are not served from this endpoint.
