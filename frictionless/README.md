# Frictionless — Dispute & Chargeback Resolution

> **Evidence-first AI for faster, fairer, transparent chargeback resolution.**
> American Express Codestreet Hackathon — Grand Finale prototype.
> Team: Sayantika Chakraborty · Soham Shah · Anumita

**Positioning:** this is an *evidence orchestration and explainable decision-support
system* that automates clear cases while escalating uncertainty — not "an AI that
decides chargebacks".

> 📘 **Comprehensive documentation:** the complete technical documentation set
> (architecture, security/threat model, API reference, UI guide, developer guide,
> diagrams, changelog) with real screenshots and rendered diagrams is available as a
> single PDF: **[`docs/FRICTIONLESS_TECHNICAL_DOCUMENTATION.pdf`](docs/FRICTIONLESS_TECHNICAL_DOCUMENTATION.pdf)**,
> with the Markdown sources in `docs/` (see index below).

```
ML for understanding.  Rules for deciding.  Humans for uncertainty.
```

---

## What it does

1. **Understands** a dispute (spaCy preprocessing + zero-shot classification into a
   36-type internal taxonomy — BART-large-MNLI in real mode, deterministic fallback in DEMO mode)
2. **Maps** the internal type → network reason code (supplied mapping, authoritative)
3. **Determines required evidence** from a YAML configuration matrix
4. **Auto-gathers** evidence through adapters (transaction, shipping, customer, merchant)
5. **Analyses images** — Stage A product verification (CLIP) + Stage B damage assessment (BLIP VQA Base)
6. **Scores every evidence item independently** (strong / moderate / weak)
7. **Runs a separate Dispute Integrity check** — advisory only, *never* auto-denies
8. **Weighs evidence with category-specific weights** (configurable thresholds)
9. **Explains** the decision with rule citations (constrained NLG — no free generation)
10. **Acts**: AUTO-APPROVE · AUTO-DENY · REPRESENT · REQUEST-MORE-EVIDENCE · ESCALATE-TO-ANALYST
11. Merchant **representment** recalculates the decision; analyst **overrides** (with
    mandatory reason) feed the learning loop. Every action lands in the **audit trail**.

## Run it (60 seconds)

```powershell
# Windows PowerShell — full guide in docs/SETUP_WINDOWS.md
cd frictionless
py -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/build_db.py --synthetic 10000     # build DB + 10k synthetic dataset
cd frontend ; npm install ; npm run build ; cd ..
cd backend ; uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```bash
# macOS / Linux
cd frictionless
python3.11 -m venv ../.venv311 && ../.venv311/bin/pip install -r requirements.txt
../.venv311/bin/python scripts/build_db.py        # reference data + curated cases
AI_MODE=real ../.venv311/bin/python scripts/resolve_seeded.py   # arrive pre-reasoned
cd frontend && npm install && npm run build && cd ..
cd backend && AI_MODE=real ../../.venv311/bin/python -m uvicorn app.main:app --port 8000
```

Open <http://127.0.0.1:8000>. Sign in as a card member (`rahul@example.com`),
press **File a dispute**, pick a charge, and describe what went wrong: resolution
starts on submit and you watch it run. Sign out, sign in as the analyst
(`analyst@example.com`), and the alert is already waiting on a case that has
already been reasoned. Every demo password is `Frictionless#2026`.

Use `AI_MODE=strict` when anyone is watching — it refuses to start rather than
quietly serving a stand-in model.

The demo is **offline-first**: no OpenAI/Amex/Visa APIs, no cloud DB, no GPU required.
If torch/transformers are installed, the same code paths run the real models
(`AI_MODE=real|auto|demo`), and the UI badge always shows what actually ran.

## The three portals

| Portal | Route | Focus |
|---|---|---|
| **Analyst console** | `/analyst` | Operations command center + 360° case workspace, overrides, fairness checks, audit trail |
| **Merchant** | `/merchant` | Amount at risk, response windows, evidence assessment, representment |
| **Card member** | `/cardmember` | Simple timeline, decision, refund, plain-language "why" |

`/demo` — eight curated scenarios with different outcomes (approve ×3, deny ×1,
request-evidence ×2, escalate ×2). **The system demonstrably says "I don't know."**

## Honesty guarantees (enforced by tests)

- UI numbers come from the backend — nothing is hardcoded in the frontend.
- If CLIP/BLIP VQA/BART did not run, the UI shows **DEMO INFERENCE / DEMO MODE**.
- `ground_truth` is read only by `scripts/run_evaluation.py`, never by the decision
  engine (`tests/test_state_and_isolation.py`).
- Integrity can escalate; it can **never** deny (`tests/test_integrity.py`).
- Counterfactual fairness check proves attribute-invariance on demand.
- All data synthetic; documents watermarked *SYNTHETIC DOCUMENT — DEMO ONLY*.

## AI modes & hardware (per-stage resolution)

Mode resolution is **per model/stage**, not global — the presence of `torch`/`transformers`
does **not** mean every model runs REAL. Each model loads independently and falls back to its
deterministic mock on failure; the *loaded* state is what `/api/system` and the UI report.

| Model | Role | RTX 3050 Ti (4 GB) | No-GPU / `AI_MODE=demo` |
|---|---|---|---|
| BART-large-MNLI | classification | REAL | DEMO |
| CLIP ViT-L/14 | Stage A product verification | REAL | DEMO |
| BLIP VQA Base (`Salesforce/blip-vqa-base`) | Stage B damage/VQA | REAL (~0.5 GB fp16, fits 4 GB) | DEMO |

`AI_MODE=auto` (default) / `real` / `demo`. A BLIP VQA failure never disables CLIP or BART.
BLIP VQA Base replaced the retired BLIP-2 (OPT-2.7B), which was too large for 4 GB.
See [`docs/MODEL_SETUP.md`](docs/MODEL_SETUP.md).

## Verified results (this repo)

| Check | Result |
|---|---|
| Backend unit + API tests | **77 / 77 passed** (incl. security + vision-fallback tests) |
| Frontend production build + `tsc --noEmit` | ✅ (Vite, 0 type errors) |
| Data validation | 9 / 9 checks passed (`validation/data_quality_report.json`) |
| Taxonomy validation | report preserved, mapping authoritative (`validation/taxonomy_validation_report.md`) |
| End-to-end (intake → … → override → audit) | **all checks passed** (`scripts/run_e2e.py`) |
| Rahul case | QD-01 → Amex 4553 → score +0.41 → AUTO-APPROVE → 81% → ₹75,000 refund |
| Classification (synthetic eval) | 98.9% mechanism-level |
| Auto-decision direction precision | 97.7% (engine is escalation-first by design) |

## Sign-in & role-based access (prototype)

Users sign in with email + password; the account determines the role (no role picker,
no persona dropdowns). A small signed session token scopes every read server-side.

Every curated scenario has a Card Member and a Merchant login, so the portals behave
like a real multi-party system. All passwords are `Frictionless#2026` (synthetic demo credentials, salted+scrypt hashed at load).

| Role | Name / Organization | Email | Password |
|---|---|---|---|
| Card Member | Rahul Sharma | `rahul@example.com` | `Frictionless#2026` |
| Card Member | Arjun Mehta | `arjun@example.com` | `Frictionless#2026` |
| Card Member | Priya Nair | `priya@example.com` | `Frictionless#2026` |
| Card Member | Meera Iyer | `meera@example.com` | `Frictionless#2026` |
| Card Member | Kabir Bose | `kabir@example.com` | `Frictionless#2026` |
| Card Member | Sara Fernandes | `sara@example.com` | `Frictionless#2026` |
| Card Member | Aditi Rao | `aditi@example.com` | `Frictionless#2026` |
| Card Member | Rohan Verma | `rohan@example.com` | `Frictionless#2026` |
| Merchant | ElectroMart | `electromart@example.com` | `Frictionless#2026` |
| Merchant | UrbanKart | `urbankart@example.com` | `Frictionless#2026` |
| Merchant | CloudTune Music | `cloudtune@example.com` | `Frictionless#2026` |
| Merchant | Aurora Home Decor | `aurorahome@example.com` | `Frictionless#2026` |
| Merchant | GameHive Digital | `gamehive@example.com` | `Frictionless#2026` |
| Merchant | SoundMax Audio | `soundmax@example.com` | `Frictionless#2026` |
| Merchant | Grand Orchid Hotel | `gradorchid@example.com` | `Frictionless#2026` |
| Merchant | OakCraft Studio | `oakcraft@example.com` | `Frictionless#2026` |
| Analyst | Operations Analyst | `analyst@example.com` | `Frictionless#2026` |

Multi-dispute identities (for realism): **Rahul Sharma** (Damaged Laptop + Duplicate
Charge), **Arjun Mehta** (Item Not Received + Refund Missing), **Sara Fernandes**
(Wrong Product + Wrong Headphones); **ElectroMart** (3 disputes) and **UrbanKart**
(2 disputes). The extra disputes are synthetic, decided by the same engines at
DB-build time, and are not part of the 8 curated demo scenarios or the evaluation set.

## Security & privacy (MVP) — see [docs/SECURITY.md](docs/SECURITY.md)

- **Authenticated, role-based access**: login → role from account → server-side scoping.
  Analyst = all; merchant = own disputes; card member = own disputes. Cross-access returns a
  uniform `404` (no existence leak). Centralized in `backend/app/services/access.py`.
- **PII presentation**: cardholder **name readable** to an authorized merchant; **card number
  masked** (`•••• 2279`); email/phone/address not exposed to merchants; CSV exports mask names.
- **Protected evidence**: receipts/documents labelled "Protected · Access controlled" and served
  only after role/ownership checks; uploads encrypted at rest (Fernet) when a key is configured.
- **No false security claims**: we demonstrate authenticated users, role-based access, masked
  PANs and protected evidence — we do not claim MFA/PCI/AES-256-everywhere.

## Repository map

```
frictionless/
├── backend/app/            FastAPI app: engines, model adapters, services, routers
│   ├── models/             ClassificationModel + VisionModel adapters (real & demo)
│   ├── engines/            classification, mapping, evidence, scoring, integrity,
│   │                       decision, burden, reasoning, fairness, vision
│   ├── services/           pipeline (10 stages + SSE), actions, audit, store
│   └── routers/            REST API (see docs/API.md)
├── frontend/               React + TypeScript + Recharts + Lucide (Vite)
├── configuration/          taxonomy, network mapping, evidence rules, thresholds, rules KB
├── data/                   curated_cases.json + generated SQLite DB
├── demo_assets/            synthetic evidence images (AI-generated) + SVG documents
├── scripts/                build_db, generate_synthetic, validate_data, tune_cases,
│                           run_e2e, run_evaluation, make_doc_svgs
├── validation/             data_quality_report.json, taxonomy_validation_report.md
├── evaluation/             results.json
├── docs/                   20 documents incl. DEMO_SCRIPT, SECURITY, ARCHITECTURE
└── tests/                  77 pytest tests (engines, API, state, isolation, security, vision, auth)
```

## Documentation index

**Primary deliverable:** [`docs/FRICTIONLESS_TECHNICAL_DOCUMENTATION.pdf`](docs/FRICTIONLESS_TECHNICAL_DOCUMENTATION.pdf)
(single integrated PDF, 45 pages, real screenshots + rendered diagrams).

| Doc | Purpose |
|---|---|
| [docs/PROJECT_DOCUMENTATION.md](docs/PROJECT_DOCUMENTATION.md) | Overview, lifecycle, journeys, testing, error handling, audit, decisions, limitations, roadmap, glossary |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | System architecture, repo tour, DB/ER, state machine, scalability |
| [docs/SECURITY.md](docs/SECURITY.md) | Role isolation, PII, encryption-at-rest, threat model |
| [docs/API_REFERENCE.md](docs/API_REFERENCE.md) | All 28 endpoints: params, bodies, roles, errors, examples |
| [docs/UI_GUIDE.md](docs/UI_GUIDE.md) | Page-by-page UI with real screenshots + design system |
| [docs/DEVELOPER_GUIDE.md](docs/DEVELOPER_GUIDE.md) | Configuration, install, running, testing, troubleshooting |
| [docs/DIAGRAMS.md](docs/DIAGRAMS.md) | Consolidated Mermaid: architecture, ER, state, sequence |
| [docs/CHANGELOG.md](docs/CHANGELOG.md) | MVP implementation summary + changes |
| [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) | The 5-minute jury demo, beat by beat |
| [docs/TECHNICAL_DESIGN.md](docs/TECHNICAL_DESIGN.md) | Engines, scoring math, thresholds |
| [docs/FEATURES.md](docs/FEATURES.md) | Every feature: what/why/who/input/output/UI/demo |
| [docs/API.md](docs/API.md) | Endpoint quick-reference (see API_REFERENCE for the full version) |
| [docs/TAXONOMY.md](docs/TAXONOMY.md) | 36 types, mapping policy, discrepancies |
| [docs/MODEL_SETUP.md](docs/MODEL_SETUP.md) | Real-model setup (BART/CLIP/BLIP VQA Base, GPU) |
| [docs/SETUP_WINDOWS.md](docs/SETUP_WINDOWS.md) | ASUS TUF / Windows install, exact commands |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Metrics, ground-truth isolation, results |
| [docs/LIMITATIONS.md](docs/LIMITATIONS.md) | What is real vs simulated, known limits |
| **[docs/FINAL_REPORT.html](docs/FINAL_REPORT.html)** | **The complete record: what was built, what was measured, what went wrong on the way, and what is not yet true** |
| [docs/graphs_explained.html](docs/graphs_explained.html) | Every graph in both decks: what it plots, where each number came from, and the caveat to state |
