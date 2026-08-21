# Grounding + RAG — Implementation Report

**Project:** Frictionless — Evidence-first Dispute & Chargeback Resolution
**Scope:** grounding Stage B damage assessment on real imagery, adding offline RAG rule
retrieval to Layer 7, and the three defects found and fixed while verifying both.
**Hardware:** RTX 3050 6 GB Laptop GPU · CUDA 13.2 · torch 2.13.0+cu130
**Status:** 94/94 tests pass · `run_e2e.py` ALL CHECKS PASSED · real mode 8/8 outcome-consistent

---

## 1. Executive summary

| | Before | After |
|---|---|---|
| Stage B provenance | zero-shot, ungrounded | `GROUNDED_CALIBRATED` on real imagery |
| Grounding corpus | none | 3,205 real photos, 4 sources, 185 MB |
| Explanation citations | 1 deterministic rule | + 3 retrieved supporting rules (81-doc FAISS index) |
| Classification (real mode) | 6/8 types, conf 0.15 | **7/8 types, 8/8 categories, conf 0.51** |
| Rahul in real mode | AR-02 → escalate ✗ | **QD-01 → AUTO_APPROVE ₹75,000 ✓** |
| Tests | 71 | **94** |

Three defects were found during verification that had nothing to do with the original
brief, and all three would have broken a live demo. They are documented in §7.

---

## 2. What grounding means here

Two distinct things, and they are not equally impressive — so they are stated separately.

**Grounding in data.** `blip-vqa-base` out of the box is zero-shot: it answers "is this
damaged?" from generic internet pretraining, having never studied a cracked screen. We
fine-tune it on real photographs of damaged products carrying human labels. Each label
becomes a question/answer pair:

```
image: dataset_grounding/train/laptop_crack/laptop_train_412.jpg
Q: "is this item damaged or broken?"                    A: "yes"
Q: "rate the severity of damage: minor, moderate, or severe"  A: "severe"
Q: "what damage is visible on this item?"               A: "a cracked laptop screen with visible fracture lines"
Q: "is this a laptop?"                                  A: "yes"
Q: "is this a package?"                                 A: "no"
```

The **photograph is real** and the **label is a human's**. Only the sentence wrapping is
templated — the standard way to build VQA supervision from a labelled classification set.
Undamaged images deliberately receive only the first question: asking a model to describe
damage on an intact item teaches it to invent damage.

**Grounding in schema.** BLIP can reply with any text, but the rule engine only understands
`{none, minor, moderate, severe}`. `vqa_questions.parse_severity()` constrains free text
into exactly those labels, and when the answer is unparseable it returns `moderate` — the
option that favours neither party. This is always on, with or without a checkpoint.

**Grounding never decides.** A grounded assessment raises **one evidence item's strength by
0.05** (`scoring.GROUNDED_STRENGTH_UPLIFT`) and does nothing else. The rule engine still
makes the decision. "ML for understanding, rules for deciding" is unchanged.

---

## 3. Datasets used

All real photographs. Nothing AI-generated was used for grounding — a model trained on
diffusion output learns the generator's idea of a crack, not what a dropped laptop
looks like.

| Source | Contributes | Images | Licence | Commercial |
|---|---|---|---|---|
| **Mobile Damage Diagnosis** (Roboflow/AbhinavPOC, via HF `harshdadiya-wappnet/mobile_damage_diagnosis`) | phone & tablet screens: crack, scratch, dead pixel, line defect | 1,000 | Apache-2.0 | yes |
| **Laptop Screen Damage Detection** (Roboflow `aanish-usman`, v2) | **laptop** screens: crack, lines, fade, spot + intact — the Rahul case | 569 | CC BY 4.0 | yes |
| **Damaged Package Detection** (Roboflow `iot-project`, **v2**) | shipping/retail boxes, damaged + intact | 1,000 | CC BY 4.0 | yes |
| **MVTec AD** — `wood`, `transistor` (via HF `Voxel51/mvtec-ad`) | timber surfaces, electronic components, intact negatives | 636 | CC BY-NC-SA 4.0 | **NO — research only** |

**Corpus totals:** 3,205 images · train 2,537 / val 638 / holdout 30 · **36.3% intact** ·
185 MB on disk (re-encoded to 384 px JPEG; raw downloads discarded).

**Why intact images are a safety property, not a nicety.** The phone dataset contains zero
undamaged images. Train on damage only and you get a model that answers "yes, damaged" to
almost anything — and in this pipeline that failure lands directly on the auto-refund path.
`download_grounding_data.py` warns below 25% intact.

**Balance within a domain matters more than the global ratio.** First attempt let intact
boxes outnumber damaged 497:250; the model learned "box = intact" and damaged-parcel recall
collapsed to **0.28**. Rebalancing to 500/500 doubled it to **0.50**. Hence
`CLASS_CAP_OVERRIDE` in the download script.

**Roboflow gotcha worth recording:** `damaged-package-detection` **v3 and v4 set
`omit: True` on every label remap**, so their exports come back entirely `Unlabeled`. Only
**v2** carries usable `damaged`/`intact` folders. Two export credits were spent discovering
this; it is now documented in the script so it is not repeated.

---

## 4. Training runs and metrics

### 4.1 BLIP VQA fine-tune

| Setting | Value |
|---|---|
| Base model | `Salesforce/blip-vqa-base` (361M params) |
| **Epochs** | **3** |
| Trainable | 275.1M (vision encoder frozen — 86M) |
| Optimizer | **Adafactor** (see below) |
| Batch | 8 × grad-accum 2 = effective 16, fp16 autocast |
| Train / val triplets | 10,841 / 2,730 |
| **Best val loss** | **0.0797** (cross-entropy) |
| Wall time | 34.4 min |

Loss per epoch: **0.1278 → 0.0773 → 0.0797**. Best checkpoint is epoch 2's; epoch 3 got
slightly worse, and the script selects on validation loss, so the saved weights are the
epoch-2 ones. That selection is the only thing standing between "grounded" and "memorised".

> **Note on RMSE.** The BLIP objective is token-level cross-entropy, not a regression, so
> RMSE is not defined for it. The meaningful squared-error metric in this system is the
> CLIP head's Brier score below — Brier *is* mean squared error on probabilities.

**Why Adafactor, not AdamW.** BLIP-VQA-base is only 86M vision out of 361M — it is mostly
text — so freezing vision saves less than it appears to. The real consumer is optimizer
state: AdamW holds two fp32 moments per trainable parameter, 2.2 GB for 275M params, on top
of 1.4 GB weights and 1.1 GB gradients. That does not fit 6 GB, and gradient checkpointing
does not help because activations are not the problem. Measured on this GPU:

| Config | Trainable | Peak VRAM | 3 epochs |
|---|---|---|---|
| **adafactor + frozen vision, bs 8** | 275M | **2.8 GB** | **~15 min** ← default |
| adafactor + full fine-tune, bs 4 | 361M | 4.8 GB | ~38 min |
| adamw + frozen vision, bs 4 | 275M | **OOM** | — |

### 4.2 Calibrated CLIP scoring head

| Metric | Value |
|---|---|
| Backbone | `openai/clip-vit-large-patch14` (frozen) |
| Train / val images | 2,537 / 638 |
| **Binary accuracy** | **0.878** |
| **Brier score (MSE)** | **0.103** → **RMSE 0.321** |
| Severity accuracy | 0.752 |

Brier 0.103 against 0.25 for always guessing 0.5. Reliability curve (`evaluation/damage_head_report.json`):

| Confidence bucket | n | model said | actually damaged |
|---|---|---|---|
| 0.0–0.1 | 48 | 0.08 | 0.08 |
| 0.2–0.3 | 116 | 0.25 | 0.21 |
| 0.4–0.5 | 37 | 0.45 | 0.51 |
| 0.5–0.6 | 31 | 0.55 | 0.84 |
| 0.8–0.9 | 70 | 0.86 | 1.00 |
| 0.9–1.0 | 170 | 0.95 | 1.00 |

Well calibrated at the extremes; the 0.4–0.5 band is a genuine coin flip. **This is what
makes the displayed confidence meaningful** — an "82%" here is a measured frequency, not
decoration.

**Division of labour:** the calibrated head produces the **number**, the fine-tuned BLIP
produces the **description**, the rule engine makes the **decision**. Asking a generative
model how confident it is yields a plausible number that means nothing.

---

## 5. Test results

### 5.1 Vision — validation set (638 images)

| Metric | Value |
|---|---|
| Accuracy | 0.878 |
| **False positives** (intact called damaged) | 8 — **rate 0.035** |
| False negatives (damage missed) | 70 — rate 0.172 |
| Specificity | 0.965 |
| Recall on damaged | 0.828 |

Per class:

| Class | Acc | | Class | Acc |
|---|---|---|---|---|
| crack | **1.00** | | parcel_intact | 0.99 |
| dead_pixel | **1.00** | | laptop_fade | 0.96 |
| line_defect | **1.00** | | good | 0.95 |
| scratch | **1.00** | | laptop_crack | 0.94 |
| laptop_lines | **1.00** | | parcel_damaged | 0.50 |
| laptop_spot | **1.00** | | wood_* / transistor_* | 0.00–0.50 |

### 5.2 Rahul's case (the flagship demo) — `AI_MODE=real`

```
CLASSIFY   QD-01 (Damaged goods received)  conf=0.28   [BART-large-MNLI, two-stage]
STAGE A    category: photo 'a laptop computer' (1.00) = listing 'a laptop computer' (0.99)
STAGE B    damaged=True  severity=severe  conf=0.926   GROUNDED_CALIBRATED
           "a cracked laptop screen with visible fracture lines"
EVIDENCE   customer_damage_photo  0.81 STRONG (grounded)
           return_policy          0.79 STRONG
DECISION   AUTO_APPROVE   score +0.41   refund ₹75,000
RULE       AMEX-C32  +RAG: AMEX-C32-EV, EVREQ-QD-01, AMEX-C32-IMG
```

The damage photo is **never seen in training** — it is a demo asset, not corpus data.

### 5.3 All 8 curated cases

| Mode | Type correct | Outcome-consistent |
|---|---|---|
| `AI_MODE=demo` | 8/8 | **8/8** |
| `AI_MODE=real` | 7/8 | **8/8** |

The single type miss is `rohan-ambiguous-case` (QD-08 vs QD-01) — the case deliberately
built to be ambiguous. It escalates to a human either way, which is the correct outcome.

### 5.4 Classification benchmark (real mode)

| | Before | After |
|---|---|---|
| Type correct | 6/8 | **7/8** |
| Category correct | 6/8 | **8/8** |
| Mean confidence | 0.15 | **0.51** |

### 5.5 Suite and end-to-end

- **`pytest tests -q` → 94 passed** (71 original + 13 grounding/RAG + 7 classifier + 3 factory)
- **`scripts/run_e2e.py` → E2E: ALL CHECKS PASSED** (10,009 synthetic disputes, all five
  outcome types exercised, counterfactual fairness invariant holds)
- `tsc --noEmit` clean · frontend production build clean

---

## 6. How it is implemented, and where

### 6.1 Grounding pipeline

```
real datasets
  └─> download_grounding_data.py   → dataset_grounding/{train,val,holdout}/<class>/
  └─> prepare_vqa_dataset.py       → data/vqa_damage/{train,val}.jsonl
  └─> finetune_blip_vqa.py         → artifacts/blip_vqa_damage/      (description)
  └─> train_damage_head.py         → artifacts/damage_head.joblib    (calibrated score)
       └─> factory.py loads the best available tier and reports which
```

| File | Status | Purpose |
|---|---|---|
| `backend/app/models/vision/download_grounding_data.py` | NEW | fetch + bucket 4 real sources; per-class caps; 384 px re-encode; writes MANIFEST + class_map + product_map |
| `backend/app/models/vision/prepare_vqa_dataset.py` | NEW | labels → VQA supervision incl. product-consistency Q&A |
| `backend/app/models/vision/finetune_blip_vqa.py` | NEW | Adafactor fp16 fine-tune sized for 6 GB |
| `backend/app/models/vision/train_damage_head.py` | NEW | calibrated logistic head on frozen CLIP + reliability report |
| `backend/app/models/vision/grounded_damage_model.py` | NEW | composes calibrated score + BLIP description; reconciles disagreement |
| `backend/app/models/vision/vqa_questions.py` | NEW | the questions defined **once**, imported by trainer and runtime |
| `backend/app/models/vision/asset_paths.py` | NEW | resolves `/assets/...` URL paths to real files |
| `backend/app/models/vision/blip_vqa_model.py` | EDIT | auto-loads checkpoint; reports `GROUNDED_VQA` vs `ZERO_SHOT` |
| `backend/app/models/vision/factory.py` | EDIT | 3-tier Stage B resolution + `grounding` block in `vision_info()` |
| `backend/app/models/vision/clip_model.py` | EDIT | shared fp16 backbone; category-based verification |
| `backend/app/models/vision/base.py` | EDIT | `DamageAssessment.provenance` field |
| `backend/app/models/vision/mock.py` | EDIT | DEMO results carry explicit `DEMO` provenance |
| `backend/app/engines/scoring.py` | EDIT | grounded uplift + `grounding_mode` on scored rows |

**Stage B resolution order** (best first), each step down reported rather than hidden:

1. `GroundedDamageAssessmentModel` — calibrated CLIP head + BLIP describer → `GROUNDED_CALIBRATED`
2. `BLIPVQADamageAssessmentModel` — BLIP alone → `GROUNDED_VQA` or `ZERO_SHOT`
3. `MockDamageAssessmentModel` — → `DEMO`

**Honest provenance is the contract.** `DamageAssessment.provenance.mode` travels with every
result and the UI renders that field rather than inferring grounding from a model name. Delete
a checkpoint and the system falls back a tier and says so.

**Training/inference drift is structurally prevented.** The integration guide flags keeping
question phrasing in sync as a hazard; both the dataset builder and the runtime adapter import
from `vqa_questions.py`, so they cannot drift. `QUESTION_SET_VERSION` is recorded in the
checkpoint and the adapter warns (and downgrades confidence) on mismatch.

### 6.2 RAG pipeline

```
data/rules_corpus/network_rules.json  (13 rules, all [SYNTHETIC DEMO RULE])
configuration/{rules_kb,evidence_rules,taxonomy}.yaml
  └─> build_rule_index.py  → 81 docs → all-MiniLM-L6-v2 → FAISS (backend/app/rag/index/)
  └─> retriever.py         → 1. hard config filter   2. dense rerank
  └─> reasoning.explain()  → citations attached beside the deterministic rule
```

| File | Status | Purpose |
|---|---|---|
| `backend/app/rag/build_rule_index.py` | NEW | embeds corpus + repo's own YAML config into FAISS |
| `backend/app/rag/retriever.py` | NEW | hybrid retrieval, lazy singleton, degrades gracefully |
| `backend/app/rag/reasoning_integration.py` | NEW | `retrieve_supporting_rules` / `attach_citations` |
| `data/rules_corpus/network_rules.json` | NEW | 13 supplementary rules, every one labelled synthetic |
| `backend/app/engines/reasoning.py` | EDIT | attaches citations; adds `cited_rules` + `retrieval` |
| `backend/app/system_info.py` | EDIT | `retrieval_backend` availability; corrected BLIP-2 string |

**The order is the safety property.** Eligibility (network + dispute type) is a **hard
configuration filter applied before** the dense rerank. An embedding can only *rank* rules
the config already says are eligible — it can never decide that a rule *governs* a case. A
document scoped to `QD-06` will not surface on a `QD-01` case even though both are quality
disputes; there is a test for exactly that.

**The governing rule is still deterministic.** `reasoning.rule_citation()` picks it from
configuration. Retrieval only adds *supporting* references beside it. No model generates
explanation text — retrieval fetches stored rule text, templates state the facts, citations
bind the two.

Live output for Rahul:

```
PRIMARY (config, deterministic):  AMEX-C32
SUPPORTING (retrieved):
   [AMEX-C32-EV]  Goods Damaged on Arrival – Evidence Standard   0.706
   [EVREQ-QD-01]  Evidence requirements – QD-01                  0.690
   [AMEX-C32-IMG] Photographic Evidence of Damage                0.663
```

### 6.3 Other files changed

| File | Change |
|---|---|
| `backend/app/models/classification/bart_mnli.py` | **two-stage classification** (§7.1) |
| `configuration/decision.yaml` | `vision:` block — Stage A thresholds + category vocabulary |
| `frontend/src/components/viewer.tsx` | grounding provenance badge in evidence viewer |
| `frontend/src/pages/CaseWorkspace.tsx` | retrieved supporting rules panel |
| `frontend/src/pages/Landing.tsx` | stale "BLIP-2" string |
| `scripts/setup_grounding.sh` | NEW — idempotent one-shot setup |
| `tests/test_grounding_and_rag.py` | NEW — 13 tests |
| `tests/test_bart_two_stage.py` | NEW — 7 tests (stubs HF pipeline; no torch needed) |
| `tests/test_vision_fallback.py` | EDIT — grounded tier made controllable + 3 new tests |
| `requirements.txt`, `.gitignore`, `models/README.md` | deps, artefact ignores, sizes |
| `docs/{LIMITATIONS,MODEL_SETUP,ARCHITECTURE,CHANGELOG,JUDGE_QA}.md` | licences, setup, design, Q21–28 |

---

## 7. Defects found while verifying (none were in the original brief)

### 7.1 BART misclassified the flagship case

Scoring all 36 taxonomy labels in one softmax spread probability across near-synonymous
labels. Rahul came out as *"Amount differs from authorization"* at **0.146**.

Fixed with **two-stage classification** — pass 1 takes the *category* (reliable at 8/8 even
when its type pick is wrong), pass 2 re-scores only that category's ~6 types — plus a domain
hypothesis template (`"This dispute is about {}."`) and keyword-enriched stage-2 labels.
Each change was measured before being kept. Result: 6/8 → **7/8** types, 6/8 → **8/8**
categories, 0.15 → **0.51** confidence.

### 7.2 Stage A CLIP verified nothing

Chasing why Rahul still would not AUTO_APPROVE revealed that **the listing image scored
0.702 against itself** — against a 0.70 threshold. The code averaged `i2i` (image-image,
~0.45–0.80) with `i2t` (image-text, which CLIP compresses to ~0.09–0.25) and tested the
blend against 0.70, a value nothing real could reach. Every image failed verification,
`product_condition` collapsed to +0.10, and Stage B results were silently demoted to
"supplementary" across the whole corpus.

Worse, raw cosine is **not discriminative on product photos at all**:

| Comparison | i2i |
|---|---|
| Same laptop, two photos | 0.693 |
| Headphones model A vs model B | 0.712 |
| **Laptop vs headphones (different products)** | **0.770** ← highest |

Fixed by using CLIP **as a contrastive model** — each image scored against a category
vocabulary, softmax, and the customer photo's category compared to the listing's. That is
near-perfect (probabilities ≥ 0.96) where raw cosine is useless. Thresholds and vocabulary
live in `configuration/decision.yaml`.

Verified fraud scenarios:

| Scenario | Result |
|---|---|
| Honest: laptop photo vs laptop listing | match ✓ |
| Laptop photo, bought headphones | **CAUGHT** |
| Desk photo, bought headphones | **CAUGHT** |
| Headphones photo, bought laptop | **CAUGHT** |
| Headphones model B vs model A | **MISSED** — see §8 |

### 7.3 Fine-tuning broke the product-consistency question

Training on damage questions only taught the model to answer *every* question with damage
vocabulary — `"is this a Laptop Pro X?"` returned *"a cracked laptop screen with visible
fracture lines"*, corrupting the `product_consistent` flag that wrong-item scoring reads.
Fixed by recording a product type per image and adding 3,478 consistency examples with both
*yes* and *no* answers. Now: `is this a laptop?` → yes · `is this a phone?` → no.

### 7.4 Smaller fixes

- **Real-mode crash** — evidence `asset_path` values are URL paths (`/assets/...`) that only
  the DEMO adapters handled via `basename`; all real adapters now resolve centrally.
- **CUDA device-side assert** in the fine-tune — `BlipForQuestionAnswering` falls back to
  `decoder_input_ids = labels`, so the `-100` padding mask hit the embedding lookup. Both
  tensors are now passed separately.
- **Two CLIP copies in VRAM** — Stage A and the grounded head each loaded their own
  (~1.7 GB wasted, OOM alongside BLIP + BART). Now one shared fp16 backbone; peak 3.37 GB.
- **Incoherent output** — `damaged=True` beside `"no visible damage"` when the two models
  disagreed. They are now reconciled: disagreement lowers confidence, caps severity, and is
  exposed as `model_agreement` in provenance.
- **Non-reproducible corpus** — the split step consumed everything in staging including
  leftovers from earlier runs (`scratch` had 425 images against a cap of 250). It now honours
  the planned set exactly.
- **transformers/sklearn 5.x API drift** — `get_image_features` returns an object not a
  tensor; `LogisticRegression(multi_class=…)` was removed.
- `evaluation/damage_head_report.json` provenance string was hardcoded and under-reported
  sources; it is now derived from the corpus manifest.

---

## 8. Limitations — stated plainly

**CLIP cannot distinguish two models within the same product category.** A wrong-item
headphones photo scores i2i **0.712 — higher than every genuine match** — and the category
check reads both as "over-ear headphones" at ~1.00. If a cardholder substitutes a different
model of the same product, **Stage A will not catch it.** This is mitigated architecturally,
not by the model: QD-03 (wrong item) requires `sku_record` and `packaging_label` as
**critical** evidence, so wrong-item claims never rest on Stage A. Sara's case resolves
correctly through that path.

**Furniture damage is not reliably detected.** `wood_scratch` scores 0.00 on validation,
`wood_color`/`wood_hole` 0.50 — 6–21 training images per class is not enough to learn from.
Rohan's oak desk with finish damage reads `damaged=False` at confidence 0.515, essentially
undecided; the case still escalates correctly, but for the wrong reason. **Do not claim
furniture coverage.** MVTec `leather`/`tile` would be the route to improving it.

**Small electronic-component defects are not detected.** `bent_lead`, `cut_lead`,
`damaged_case`, `misplaced` all score 0.00 — 6 training images each.

**Damaged parcels are detected about half the time** (0.50). Better than the 0.28 before
rebalancing, but a crushed box is a subtle signal next to a shattered screen.

**Overall false-negative rate is 17.2%** against a 3.5% false-positive rate. The model is
deliberately conservative — it misses damage more often than it invents it, which is the
safer direction when the failure mode is an automatic refund.

**Stage A thresholds are calibrated on 6 demo image pairs.** That is a calibration, not a
validation.

**The rule corpus is synthetic.** Every entry is labelled `[SYNTHETIC DEMO RULE]` and a test
enforces the marker. They demonstrate the citation mechanism; they are not legal authority.

**MVTec AD is CC BY-NC-SA 4.0 — non-commercial.** This grounding corpus **cannot be used in
a commercial deployment as-is**. The other three sources are Apache-2.0 / CC BY 4.0. A
production system would need licensed or first-party damage imagery.

**Demo images are AI-generated.** The evidence assets are synthetic product photos; the
grounding corpus is real photographs. Behaviour on real customer uploads may differ.

**BART confidence sits below the 0.65 gate** for some cases (Rahul 0.28). A 6-way zero-shot
softmax is not on the same scale as the deterministic classifier's 0.97. The gate is
informational — `requires_human_classification` is computed but not consumed downstream — so
it does not block decisions. Left unchanged rather than tuned to flatter the demo.

---

## 9. Artefact locations

| Artefact | Path | Size |
|---|---|---|
| **BLIP fine-tuned checkpoint** | `backend/app/models/vision/artifacts/blip_vqa_damage/` | **1.4 GB** |
| **Calibrated CLIP head** | `backend/app/models/vision/artifacts/damage_head.joblib` | 24 KB |
| Calibration report | `evaluation/damage_head_report.json` | 2.6 KB |
| RAG FAISS index | `backend/app/rag/index/` | 172 KB |
| Grounding corpus | `dataset_grounding/` | 185 MB |
| VQA triplets | `data/vqa_damage/` | 2.6 MB |
| Cached Roboflow exports | `dataset_grounding/.sources/` | 84 MB |
| Base model weights (shared HF cache) | `~/.cache/huggingface/hub/` | 4.7 GB |

All artefacts are **git-ignored** — 1.4 GB does not belong in a repo. They exist only on this
machine; regenerate elsewhere with `bash scripts/setup_grounding.sh --full`.

The adapters locate them by path automatically: `blip_vqa_model.py` checks for
`artifacts/blip_vqa_damage/config.json`, `grounded_damage_model.py` for `damage_head.joblib`.

---

## 10. Commands

### Run the prototype

```bash
cd /home/hp/Downloads/amex_hack_codes/frictionless

# DEMO mode — precomputed inference, fastest, fully deterministic
PIPELINE_FAST=1 AI_MODE=demo .venv/bin/python -m uvicorn backend.app.main:app --port 8000

# REAL mode — grounded models (BART + CLIP + grounded BLIP + FAISS)
AI_MODE=real HF_HUB_OFFLINE=1 .venv/bin/python -m uvicorn backend.app.main:app --port 8000

# open http://127.0.0.1:8000  →  Demo Scenarios  →  RUN AI RESOLUTION
```

Frontend dev server (optional — the built UI is already served at `:8000`):

```bash
cd frontend && npm install && npm run dev     # http://localhost:5173
```

### Verify

```bash
.venv/bin/python -m pytest tests -q                          # 94 passed
.venv/bin/python scripts/run_e2e.py http://127.0.0.1:8000    # server must be running
```

### Rebuild everything from scratch

```bash
bash scripts/setup_grounding.sh           # corpus + triplets + RAG index (CPU)
bash scripts/setup_grounding.sh --full    # + BLIP fine-tune + CLIP head (~40 min, GPU)

# database (NOTE: --synthetic is required for the 10k analytics dataset)
.venv/bin/python scripts/build_db.py --synthetic 10000
```

### Individual steps

```bash
export ROBOFLOW_API_KEY=...   # only needed for the laptop + parcel sources
.venv/bin/python backend/app/models/vision/download_grounding_data.py --cap-per-class 250 --intact-cap 0
.venv/bin/python backend/app/models/vision/prepare_vqa_dataset.py
.venv/bin/python backend/app/models/vision/finetune_blip_vqa.py --epochs 3
.venv/bin/python backend/app/models/vision/train_damage_head.py
.venv/bin/python backend/app/rag/build_rule_index.py
```

Stronger (slower) fine-tune, if you want the vision encoder to adapt too:

```bash
.venv/bin/python backend/app/models/vision/finetune_blip_vqa.py --epochs 3 --no-freeze-vision --batch-size 4
```

### Environment

Nothing further to install — `torch 2.13.0+cu130`, `transformers 5.15.1`,
`sentence-transformers`, `faiss-cpu`, `scikit-learn` are all in `.venv`, and all four base
models are cached. `HF_HUB_OFFLINE=1` avoids network calls at demo time.

---

## 11. What works now

- ✅ Stage B grounded on 3,205 real photographs; provenance honestly reported at four levels
- ✅ Screen damage detection at **1.00** across crack / dead-pixel / line-defect / scratch / laptop classes
- ✅ Calibrated confidence with a published reliability curve (Brier 0.103, RMSE 0.321)
- ✅ Rahul's case in **real** mode: QD-01 → AUTO_APPROVE → ₹75,000, correct rule, correct citations
- ✅ Offline RAG with config-filter-before-rerank; 81 documents; no network, no API keys
- ✅ Category-level wrong-product fraud caught by Stage A
- ✅ 8/8 outcome-consistent in both demo and real mode
- ✅ 94/94 tests, E2E all checks passed, frontend builds clean
- ✅ Every feature degrades gracefully and says so — no index, no checkpoint, or no torch all
  produce working systems that report reduced capability rather than pretending

## 12. Recommended next steps

1. **Furniture** — add MVTec `leather` + `tile` (~875 MB download) if furniture claims matter.
2. **Wrong-item within category** — needs a fine-grained retrieval model or reliance on SKU
   records (already required by config). CLIP will not solve this.
3. **Parcel recall** — 0.50 is weak; more damaged-box imagery would help.
4. **Rotate the Roboflow API key** — it was shared in a chat transcript. ~10 export credits remain.
5. **Commercial licensing** — replace MVTec before any commercial use.
