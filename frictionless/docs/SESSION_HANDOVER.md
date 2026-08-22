# Handover — grounding, RAG, vision, documents, deployment

Written 22 August 2026. Everything below is on `soham/grounding`; **main is untouched.**

---

## 1. Run it

```bash
# environment (Python 3.11 via uv — .venv is 3.9 and cannot boot the app)
export PATH="$HOME/.local/bin:$PATH"
uv venv .venv311 --python 3.11
uv pip install --python .venv311/bin/python fastapi uvicorn pyyaml cryptography \
  pytest httpx spacy torch transformers pypdf rank_bm25 huggingface_hub \
  joblib scikit-learn rapidocr-onnxruntime pillow numpy prometheus_client

# artefacts (git-ignored build outputs: weights, corpus, index, database)
./.venv311/bin/python scripts/prepare_models.py

# run — STRICT so it refuses to start rather than silently use stand-ins
cd backend && AI_MODE=strict ../../.venv311/bin/python -m uvicorn app.main:app \
  --host 127.0.0.1 --port 8000
```

Logins: `rahul@example.com` (card member), `electromart@example.com` (merchant),
`analyst@example.com` (analyst) — all `Frictionless#2026`.

Node is not installed system-wide; a portable v22 sits at
`/tmp/node-v22.14.0-darwin-arm64/bin` for `npm run build`.

---

## 2. What the numbers are

| | before | after |
|---|---|---|
| Classification, unseen wording | 15/18 category | **18/18** |
| Cases below the confidence gate | 8 of 8 | **1 of 8** |
| Damage detection | BLIP: 0.34 on a cracked screen | **0.9655** binary |
| Damage severity | — | **0.8561** (4-class) |
| Calibration (Brier) | 0.1030 | **0.0252** |
| Documents read | 0 | 9, cross-checked against the record |
| Rule citations | 6-line hard-coded dict | **494 passages**, version-hashed |
| Ground-truth outcomes | — | **8/8** |
| Tests | 44 | **101** |

Per product (severity): phone 0.991 · laptop 0.933 · luggage 0.837 · mixed 0.751 ·
shoe 0.687. **Never quote the aggregate** — it hides that shoe is weak and that shoe
binary at 1.000 is probably a shortcut (intact footwear is catalogue photography,
damaged footwear is macro imagery, so the model may be separating photo *style*).

---

## 3. The findings that cost the most to establish

**The demo flattered the system.** With real models loaded, one in four
quality-of-goods cases misrouted and every case fell below the confidence gate. The
published results held in DEMO mode only. Found by building
`scripts/baseline_compare.py` and running both modes; nobody had compared them.

**CLIP cannot establish product identity.** A *different* headphone model scored
0.713 against its listing; the *genuine* laptop scored 0.693. No threshold separates
them — CLIP encodes category, not instance. Identity now comes from the SKU record
(`SMS-PRO-ANC` vs `SMS-LT-BLK`), which is exact and auditable. **Do not try to tune
this.**

**A reference corpus with no negatives is not a classifier.** Our AI-generated
library scored 63.9% on 638 real photographs — precisely the base rate — because all
twelve categories were problem categories. It could only vote "damaged".

**Removing non-commercially-licensed data made the model better.** Dropping MVTec AD
lifted binary accuracy 0.8777 → 0.9045 and halved the Brier score. Industrial wood
and transistor imagery is off-domain for consumer disputes.

**We were tuning on the wrong distribution.** Models trained on real photographs
score *worse* on this repo's AI-generated demo assets. That is a domain gap, not
evidence that zero-shot is better. Real customers submit real photographs.

**OCR fails silently.** At heavy degradation, extraction returned a value *every
time* and was wrong more than half. Confidence separates the regimes without overlap,
so verification abstains below 0.93 and asks for a clearer photograph.

**The rulebook already contains the evidence matrix.** The Merchant Regulations
specify, per reason code, "Information provided with the Chargeback" (the card
member's burden) and "Support required to request a Chargeback Reversal" (the
merchant's). `evidence_rules.yaml` was a hand-typed guess at something Amex
publishes.

**Five reason codes in our config are wrong.** `C08` is goods-not-received, not
credit-not-processed (that is `C02`); `C33` should be `C31`; `F10` is "missing
imprint". Awaiting mentor confirmation before correcting.

---

## 4. Architecture, by stage

| stage | what changed |
|---|---|
| 01 Classification | `deberta-v3-large-zeroshot`, prompt framed as a *complaint*, confidence as a top-vs-runner-up margin, gate calibrated per backend from measured accuracy |
| 03 Requirements | evidence **roles** (what question an item answers) + alias families; a within-category retype no longer fabricates a missing item |
| 05 Image | Stage A category only · **Stage A2 relevance gate** · Stage B trained head · reference matches (advisory) |
| 05b Evidence quality | **new SSE stage** — unusable photos reported immediately, not at stage 10 |
| 05e Documents | **new** — PDF/SVG/OCR, cross-checked against the transaction record, ±0.08 reliability |
| 08 Decision | unchanged and deliberately so. Confidence decides *whether*; facts decide *how much*. The score never multiplies the refund |
| 09 Explanation | real retrieval over 494 passages, quoted with section, page, URL, sha256, filtered to the edition in force **on the transaction date** |

Cross-cutting: background resolution on filing (`services/jobs.py`), notifications
to all three roles (`services/notifications.py`), SMTP with a local outbox
(`services/mailer.py`), Prometheus metrics matching Sayantika's dashboards
(`observability/metrics.py`), strict mode and preflight (`startup.py`).

---

## 5. Deliberate design choices, and why

**Frozen encoder + fitted linear head, not fine-tuning.** A fine-tuned network
outputs 0.83 and cannot say why. A head over a fixed encoder stays traceable,
retrains in seconds, and yields calibrated frequencies rather than a softmax over
prompts someone wrote.

**Retrieval derives config; humans promote it.** Evidence requirements decide whether
a case can auto-resolve, so they must not shift because a parser behaved differently
on a re-run. `evidence_rules_derived.yaml` is `status: staging`.

**Reference images are advisory and can never move the score.** Marked
`influences_decision: false` in code so nobody wires it in by accident.

**Gates remove questions rather than tune answers.** A severity model asked about a
barcode answers 0.713 because it must answer something. So it is not asked.

**Threads, not a task queue.** `/api/ops/queue` reports `durable: false` and says
in-flight jobs are lost on restart. The interface is queue-shaped so Celery swaps in
later.

**Email is best-effort over a local outbox.** Storage is the source of truth: a demo
should not depend on venue wifi, and a mail outage must never fail a dispute.

---

## 6. Open work

1. **Live status in all three UIs** — the backend is ready (`/api/disputes/{id}/progress`, notification feed); the UI is not. This is what makes the switch-actors demo work.
2. **Analyst dashboard rebuilt** around pre-reasoned cases instead of a "run" button.
3. **Rule-refresh endpoint** — staging/promotion machinery exists, has no route.
4. **Docker never built** — written, unverified, no Docker on the dev machine.
5. **Derived evidence rules** — 14 codes staged, awaiting review.
6. **Reason-code corrections** — awaiting mentor confirmation.
7. **Branch reconciliation** — see below.

---

## 7. The coordination problem

Three people built grounding + RAG independently. Sayantika's
`grounding-rag-observability` overlaps this branch on **14 core files** and cannot be
merged cleanly — they are two implementations of the same subsystems. Her `ops/`
directory was pulled in (that alone); the rest is unresolved.

The same duplication happened four times: grounding, RAG, the rule corpus, and
Docker/compose. Before building anything, check whether a teammate already has it.

---

## 8. Scripts worth knowing

| script | what it does |
|---|---|
| `prepare_models.py` | builds/verifies every artefact; `--check` for a health probe |
| `baseline_compare.py` | runs all curated cases in one mode, scores against **ground truth**, diffs two runs |
| `bench_classifier.py` | scores any zero-shot checkpoint on tune + held-out sets |
| `fetch_rules.py` / `build_rule_index.py` | rule corpus and hybrid index |
| `derive_evidence_rules.py` | extracts the evidence matrix from the rulebook |
| `build_unified_damage_model.py` | trains the damage head across all corpora |
| `ocr_pressure_test.py` | document extraction vs photograph degradation |
| `experiment_real_transfer.py` | does synthetic reference data transfer to real photos |

Visual reports live in `docs/*.html` — `product_architecture.html` is the interactive
drill-down; `status.html` is the summary.
