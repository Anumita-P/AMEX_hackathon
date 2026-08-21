# Frictionless — Changelog (Part 8)

## 1.3.0 — Grounding + RAG (current)

Both additions are **additive**. No decision logic, threshold, taxonomy, weight
or synthetic dataset changed. Both degrade to the previous behaviour when their
artefacts are absent, and both report which state they are in rather than
letting the UI assume.

### Added — grounding (Stage B)
- `backend/app/models/vision/download_grounding_data.py` — fetches and buckets a
  real damage-image corpus into `dataset_grounding/train|val|holdout/<class>/`,
  re-encoding to 384 px JPEG and discarding the raw download. Sources:
  Mobile Damage Diagnosis (Apache-2.0) and MVTec AD `wood` + `transistor`
  (CC BY-NC-SA 4.0, non-commercial — recorded in LIMITATIONS.md). Selective
  per-file download via MVTec's own manifest rather than pulling 5.3 GB.
  Warns when intact images fall below 25% of the corpus.
- `prepare_vqa_dataset.py` — real image labels → VQA triplets (train/val JSONL).
  Refuses to proceed with an empty val split.
- `finetune_blip_vqa.py` — fine-tunes `blip-vqa-base` (fp16, frozen vision
  encoder, grad accumulation; sized for 4–6 GB VRAM, CPU fallback).
- `train_damage_head.py` — calibrated logistic head on frozen CLIP embeddings;
  writes `evaluation/damage_head_report.json` with accuracy, Brier score and a
  reliability curve.
- `grounded_damage_model.py` — composes calibrated CLIP score + BLIP description.
- `vqa_questions.py` — the four VQA questions defined **once** and imported by
  both the dataset builder and the runtime adapter, so training and inference
  phrasing cannot drift (the integration guide flagged this as a hazard).
- `asset_paths.py` — resolves stored `/assets/...` URL paths to real files.

### Added — RAG (Layer 7)
- `backend/app/rag/{build_rule_index,retriever,reasoning_integration}.py` —
  offline FAISS index over `all-MiniLM-L6-v2` embeddings; 81 documents from
  `data/rules_corpus/network_rules.json` plus this repo's own `rules_kb.yaml`,
  `evidence_rules.yaml` and `taxonomy.yaml`.
- `data/rules_corpus/network_rules.json` — 13 supplementary rules, every one
  labelled `[SYNTHETIC DEMO RULE]` (asserted by a test).
- `scripts/setup_grounding.sh` — idempotent one-shot setup.

### Changed
- `blip_vqa_model.py` — auto-loads the fine-tuned checkpoint when present and
  reports `GROUNDED_VQA` vs `ZERO_SHOT`; constrains severity to the fixed
  `{none,minor,moderate,severe}` schema; warns on question-set version drift.
- `models/vision/base.py` — `DamageAssessment.provenance` field.
- `models/vision/factory.py` — Stage B resolution order (grounded → BLIP →
  mock); `vision_info()` gains a `grounding` block.
- `models/vision/mock.py` — DEMO results now carry explicit `DEMO` provenance.
- `engines/scoring.py` — a grounded assessment raises image-evidence strength by
  `GROUNDED_STRENGTH_UPLIFT` (0.05) and nothing else; scored rows carry
  `grounding_mode`.
- `engines/reasoning.py` — attaches retrieved supporting citations beside the
  **deterministic** primary citation; adds `cited_rules` and `retrieval`.
- `system_info.py` — corrected the stale `BLIP-2` backend string, added VRAM
  estimates and `retrieval_backend` availability.
- `clip_model.py` — resolves URL asset paths (previously crashed in real mode).
- Frontend: evidence viewer shows grounding provenance; case workspace lists
  retrieved supporting rules.

### Fixed
- Real-mode Stage A/B crashed on `FileNotFoundError` because evidence
  `asset_path` values are URL paths (`/assets/...`), which only the DEMO
  adapters handled (via `basename`). All real adapters now resolve centrally.
- RAG eligibility: a document scoped to a specific type (`QD-06`) no longer
  matches sibling types in the same category (`QD-01`) — a damaged-goods case
  was citing "counterfeit product received".

### Tests
- `tests/test_grounding_and_rag.py` — 13 tests. 71 → **83 passing**. They assert
  honesty invariants (never claim grounding that did not happen; retrieval never
  outranks configuration), so they pass with or without the artefacts present.

## 1.2.0 — BLIP VQA Base replaces BLIP-2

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
