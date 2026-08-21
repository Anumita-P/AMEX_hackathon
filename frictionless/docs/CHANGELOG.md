# Frictionless — Changelog (Part 8)

## 1.2.0 — BLIP VQA Base replaces BLIP-2 (current)

### Changed
- `backend/app/models/vision/blip_vqa_model.py` (NEW adapter `BLIPVQADamageAssessmentModel`)
  uses `BlipProcessor` + `BlipForQuestionAnswering` from `Salesforce/blip-vqa-base`
  (CUDA fp16 when available, else CPU fp32; no offloading/quantization), preserving the
  `DamageAssessmentModel.assess(...)` interface and the four VQA intents.
- `backend/app/models/vision/factory.py` — `_try_blip_vqa()` loads the new adapter
  independently; reporting adds per-stage `checkpoint` fields.
- `backend/app/models/vision/clip_model.py` — minimal inference bug-fix so CLIP runs REAL
  under current transformers (single-modality embedding via full forward); model unchanged.
- `backend/app/models/vision/base.py`, `mock.py` — docstring/`checkpoint` attrs for reporting.

### Removed
- `backend/app/models/vision/blip2_model.py` (BLIP-2 OPT-2.7B adapter — too large for 4 GB).

### Tests
- `tests/test_vision_fallback.py` updated to the new adapter + name/checkpoint reporting tests
  (7 vision tests; suite now 71).

### Verified
- Real-inference smoke (`scripts/real_vision_smoke.py`): BLIP VQA Base + CLIP each performed one
  genuine inference (CPU in CI; CUDA on the laptop).

### Documented
- MODEL_SETUP / ARCHITECTURE / DIAGRAMS / PROJECT_DOCUMENTATION / JUDGE_QA / LIMITATIONS /
  DEVELOPER_GUIDE / README updated to CLIP + BLIP VQA Base; PDF regenerated.

## 1.1.0 — Per-stage AI fallback + honest reporting

### Changed
- `backend/app/models/vision/factory.py` — decoupled CLIP (Stage A) and BLIP-2 (Stage B)
  construction into independent `_try_clip`/`_try_blip2` try/except; one failure no longer
  disables the other. `vision_info()` now returns per-stage `{model, mode}` + `stages.{A,B}`
  (source of truth) while keeping legacy flat fields.
- `backend/app/routers/health.py` — `/api/system` `ai.vision_backend` and new
  `ai.vision_stages` derived from the **loaded** factory state (no overclaim).
- `backend/app/services/pipeline.py` — Image Analysis SSE detail now per-stage
  (`Stage A · … — REAL/DEMO · model | Stage B · …`).
- `frontend/src/components/viewer.tsx` — evidence viewer shows aggregate + per-stage REAL/DEMO
  badges and model names.

### Added
- `tests/test_vision_fallback.py` (5 tests): CLIP-ok+BLIP-fail → A REAL/B DEMO; both-fail → both
  DEMO; both-ok → both REAL; demo → both DEMO; reporting matches each stage + legacy fields.

### Documented
- Per-stage resolution, RTX 3050 Ti (4 GB) verified config (BART REAL / CLIP REAL / BLIP-2 DEMO),
- independent-fallback diagrams, `/api/system` schema, per-stage UI wording across
  MODEL_SETUP / ARCHITECTURE / DIAGRAMS / API_REFERENCE / UI_GUIDE / README. PDF regenerated.

### Not changed
- Decision logic, classification logic, DB/schema, encryption, RBAC, BLIP-2/CLIP adapters,
  unrelated UI.

## 1.0.0 — Security & documentation MVP

### Added — role-based access & data isolation
- `backend/app/services/access.py`: `Actor`, `resolve_actor` (demo-identity dependency),
  `scope_clauses`, `ensure_can_view` (uniform 404), `ensure_analyst`.
- Server-side scoping on `/api/cases`, `/api/reports/*`; ownership checks on case detail,
  evidence, audit, merchant-response; analyst-only guards (override/counterfactual/feedback).
- `frontend/src/identity.ts` demo identity store; `api.ts` attaches identity to all requests.
- Identity selector UIs: Merchant "Select merchant", Card Member "Select card member",
  "Showing disputes for …" lines; analyst export-report buttons.
- `/api/identities/merchants` and `/api/identities/card-members` directories.

### Added — PII protection
- `backend/app/services/pii.py` (`mask_name/email/phone`) + role projections in `store.py`;
  customer names masked in all CSV exports; city removed for merchant views.

### Added — encrypted evidence
- `backend/app/services/crypto.py` (Fernet, `EVIDENCE_ENCRYPTION_KEY`),
  `POST /api/evidence/upload` (503 without key), `GET /api/evidence/{id}/download`
  (decrypt after ownership), `.env.example`, `.gitignore` entries, merchant upload UI.

### Added — reporting
- `backend/app/routers/reports.py`: scoped `summary` + `disputes.csv`.

### Added — database
- Indexes `idx_disputes_merchant`, `idx_disputes_card_member` + `db.ensure_indexes()`
  idempotent startup migration.

### Added — quality & docs
- `tests/test_security.py` (12 tests) — suite now **64 tests**.
- Documentation set: PROJECT_DOCUMENTATION, ARCHITECTURE (rewritten), SECURITY (rewritten),
  API_REFERENCE, UI_GUIDE, DEVELOPER_GUIDE, DIAGRAMS, CHANGELOG + real screenshots
  (`scripts/capture_screenshots.py`, `docs/figures/`), PDF build (`scripts/build_docs_pdf.py`).

### Changed
- `requirements.txt`: +`cryptography`.
- `README.md`: professional entry point linking all docs.

### Not changed
- All engine/model/pipeline logic (classification, scoring, integrity, decision, reasoning,
  vision adapters, SSE pipeline) — untouched by the security/documentation work.

## 0.9.0 — Prior MVP (context)
- 10-stage SSE pipeline; 36-type taxonomy; evidence/scoring/integrity/decision engines;
  three portals; demo scenarios; synthetic dataset (10k) + 8 curated cases; audit trail;
  counterfactual fairness; analyst override + feedback loop; DEMO/REAL model adapters.
