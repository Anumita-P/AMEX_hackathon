# Model Setup — Per-Stage REAL / DEMO Resolution

> **v1.2:** the Stage-B damage/VQA model is now **`Salesforce/blip-vqa-base`**
> (BlipProcessor + BlipForQuestionAnswering), replacing the retired
> `Salesforce/blip2-opt-2.7b`, which was far too large for the 4 GB target GPU.
> Mode resolution remains **per model/stage**: each model loads independently and
> falls back to its deterministic mock on failure; the *actually loaded state* is the
> source of truth reported by `GET /api/system` and the UI.

```
AI_MODE=auto   (default) each model runs REAL where it can actually load, else DEMO
AI_MODE=real             attempt real models; each falls back independently if it can't load
AI_MODE=demo             deterministic/mock inference only; no downloads required
```

## Resolution tree

```
Classification                 Vision
└── BART-large-MNLI          ├── Stage A · CLIP ViT-L/14                 REAL / DEMO (independent)
    REAL / DEMO              └── Stage B · BLIP VQA Base (blip-vqa-base)  REAL / DEMO (independent)
```

A failure in the VQA model **does not** cause CLIP (or BART) to become DEMO, and vice-versa.
Independent per-stage try/except live in `backend/app/models/vision/factory.py`
(`_try_clip` / `_try_blip_vqa`).

## Why BLIP VQA Base replaced BLIP-2

- **Much smaller:** ~0.5 GB fp16 vs ~5.4 GB+ for BLIP-2 OPT-2.7B → fits the 4 GB GPU.
- **Purpose-built for VQA:** `BlipForQuestionAnswering` is exactly the image-questioning
  task the damage stage performs.
- **Practical for a live demo:** loads quickly and runs real inference on 4 GB (or CPU).
- **Retains a DEMO fallback** if real inference cannot initialize.

## Tested hardware (verified configuration)

- **GPU:** NVIDIA GeForce RTX 3050 Ti Laptop GPU · **4 GB VRAM** · CUDA available.
- Real-inference smoke test (`scripts/real_vision_smoke.py`) loaded both vision models and
  performed one genuine inference each (verified on CPU in CI; on the laptop the CUDA path is used).

| Model | Checkpoint | Status on 4 GB GPU | Why |
|---|---|---|---|
| BART-large-MNLI | `facebook/bart-large-mnli` | **REAL** | ~1.6 GB fp32 fits |
| CLIP ViT-L/14 | `openai/clip-vit-large-patch14` | **REAL** | ~1.7 GB fp32 / ~0.9 GB fp16 fits |
| BLIP VQA Base | `Salesforce/blip-vqa-base` | **REAL** | ~0.5 GB fp16 fits comfortably |

On a machine **without** torch/transformers (or with `AI_MODE=demo`), all report DEMO.

## Classification — BART-large-MNLI (zero-shot)

- Files: `backend/app/models/classification/` (`base.py`, `bart_mnli.py`, `deterministic.py`, `factory.py`).
- GPU used automatically when available. Fallback: `DeterministicClassifier` (labelled DEMO).

## Stage A — CLIP ViT-L/14 (product verification)

- File: `backend/app/models/vision/clip_model.py`. Dual check
  `combined = 0.6·i2i + 0.4·i2t`, threshold **0.70**.
- Loads independently (`_try_clip`); on any error only Stage A falls back to `MockVisionModel`.

## Stage B — BLIP VQA Base (damage / visual QA)

- File: `backend/app/models/vision/blip_vqa_model.py` (`BLIPVQADamageAssessmentModel`).
- Uses `BlipProcessor` + `BlipForQuestionAnswering` from `Salesforce/blip-vqa-base`.
- Device/dtype: CUDA fp16 when available, else CPU fp32 (no quantization / offloading).
- Four VQA questions preserving the prior intent: *Is the item damaged? / What type of damage is
  visible? / Is the damage severe, moderate, or minor? / Is this a [product type]?*
- Loads independently (`_try_blip_vqa`); on any error only Stage B falls back to
  `MockDamageAssessmentModel`. **Never** claimed REAL when it didn't load.

## Honest runtime reporting

`GET /api/system` derives the vision summary from the loaded factory state, not from a
capability check. Example shape (values reflect the actual runtime):

```json
{
  "ai": {
    "requested_mode": "auto",
    "effective_mode": "real",
    "classification_backend": "BART-large-MNLI (zero-shot)",
    "vision_backend": "Stage A: CLIP ViT-L/14 (real) + Stage B: BLIP VQA Base (real)",
    "vision_stages": {
      "A": { "name": "Product Verification", "model": "CLIP ViT-L/14", "checkpoint": "openai/clip-vit-large-patch14", "mode": "real" },
      "B": { "name": "Damage Assessment", "model": "BLIP VQA Base", "checkpoint": "Salesforce/blip-vqa-base", "mode": "real" }
    }
  },
  "vision": {
    "product_verification": { "model": "CLIP ViT-L/14", "mode": "real" },
    "damage_assessment": { "model": "BLIP VQA Base", "mode": "real" }
  }
}
```

The Image Analysis SSE stage and the evidence viewer show the same per-stage status, e.g.
`Stage A · Product Verification — REAL · CLIP ViT-L/14 | Stage B · Damage Assessment — REAL · BLIP VQA Base`
(or `— DEMO · MockDamageAssessmentModel` when the VQA model could not load).

## GPU detection

`backend/app/system_info.py` probes torch CUDA first, then `nvidia-smi`;
reports `{cuda_available, gpu_name, vram_gb}` — nothing hardcoded.

## Offline guarantee

No stage requires internet at demo time once models are cached; in DEMO mode nothing is
downloaded. No OpenAI/Amex/Visa/cloud APIs are ever used.

---

# Grounding Stage B on real damage imagery

Out of the box `blip-vqa-base` is **zero-shot**: it answers "is this damaged?"
from generic internet pretraining, having never specifically studied cracked
screens or dented parcels. Its answers are plausible but unanchored.
*Grounding* means anchoring those judgments in real domain evidence — here, by
fine-tuning on real photographs of damaged products with human labels.

There is a second, complementary sense of grounding that is always on:
constraining the model's free text into the fixed `{none, minor, moderate,
severe}` schema the rule engine consumes. That lives in
`backend/app/models/vision/vqa_questions.py::parse_severity`.

## The pipeline

```
real datasets
  -> download_grounding_data.py   dataset_grounding/train|val|holdout/<class>/
  -> prepare_vqa_dataset.py       data/vqa_damage/{train,val}.jsonl
  -> finetune_blip_vqa.py         artifacts/blip_vqa_damage/   (description)
  -> train_damage_head.py         artifacts/damage_head.joblib (calibrated score)
  -> the adapters load whatever exists and report which
```

## Commands

```bash
# 1. fetch + bucket the corpus (~975 MB transient, ~95 MB kept)
python backend/app/models/vision/download_grounding_data.py --cap-per-class 250

# 2. build VQA supervision from the real labels
python backend/app/models/vision/prepare_vqa_dataset.py

# 3. ground the models (one-time; re-run only when the data changes)
python backend/app/models/vision/finetune_blip_vqa.py --epochs 3
python backend/app/models/vision/train_damage_head.py
```

Step 3 needs `torch` + `transformers`; the fine-tune takes roughly 20–60 min on
a 4–6 GB laptop GPU and falls back to CPU (slow, but it completes). It is sized
for small VRAM: fp16 autocast, frozen vision encoder, batch 4 × grad-accum 4.

## Division of labour, and why

| Output | Produced by | Why |
|---|---|---|
| confidence / score | calibrated CLIP head | a logistic model calibrated on held-out data; its 0.82 is a measured frequency, not decoration |
| damage description | fine-tuned BLIP VQA | generative text is good at describing, and a bad place to source a number from |
| **the decision** | **the rule engine** | unchanged — neither model decides anything |

## Train and val — you need both

- **train** — the model learns from these. Without it there is no grounding.
- **val** — never trained on. It selects the best checkpoint (val loss) and
  produces the calibration numbers in `evaluation/damage_head_report.json`.
  Without a val split, an "82% confidence" on screen is decoration.

`download_grounding_data.py` also withholds ~30 images into
`dataset_grounding/holdout/`, seen by neither split. Demo from those and
"it works on images it has never seen" is a claim you can actually make.

## Class balance is a safety property

The script warns when intact images fall below 25% of the corpus. Take it
seriously: a damage-heavy training set produces a model that answers
"yes, damaged" to almost anything, and in this pipeline that failure lands
directly on the auto-refund path. The `good` class (MVTec `train/good`
folders) is what prevents it.

## Honest provenance

`DamageAssessment.provenance.mode` is the source of truth, and the factory
mirrors it at `vision_info().grounding`:

| Mode | Meaning |
|---|---|
| `GROUNDED_CALIBRATED` | calibrated CLIP head + BLIP describer both loaded |
| `GROUNDED_VQA` | fine-tuned BLIP checkpoint loaded, no calibrated head |
| `ZERO_SHOT` | base `blip-vqa-base`, **not** fine-tuned |
| `DEMO` | precomputed deterministic fixtures; no neural model ran |

Never surface "grounded" in the UI without reading this field.

A grounded assessment raises that evidence item's strength by
`scoring.GROUNDED_STRENGTH_UPLIFT` (0.05) and nothing else.

## Keeping training and inference in sync

Fine-tuned behaviour only transfers when inference asks the questions using the
training phrasing. Both `prepare_vqa_dataset.py` and the runtime adapter import
the strings from `vqa_questions.py`, so they cannot drift. If you change a
question, bump `QUESTION_SET_VERSION` — the adapter records it in provenance
and downgrades confidence when a checkpoint was trained against a different set.

---

# RAG — rule retrieval for the reasoning engine

Fully offline: `all-MiniLM-L6-v2` embeddings (~80 MB, CPU) in a FAISS flat
index. No cloud, no API keys.

```bash
pip install sentence-transformers faiss-cpu
python backend/app/rag/build_rule_index.py
```

Indexed corpus (81 documents): the synthetic rule corpus
(`data/rules_corpus/network_rules.json`), plus this repo's own
`configuration/rules_kb.yaml`, `evidence_rules.yaml` and `taxonomy.yaml`.
Folding the existing config in means retrieval can only ever surface rules the
system already ships.

Retrieval order — and the order is the point:

1. **Hard config filter** — network + dispute-type eligibility. An embedding is
   never permitted to decide that a rule *governs* a case; it may only rank
   rules the configuration already says are eligible.
2. **Dense rerank** — FAISS cosine similarity over the structured decision facts.

The **primary** citation still comes from `reasoning.rule_citation()`, a
deterministic config lookup. Retrieval only adds *supporting* references beside
it, exposed as `explanation.cited_rules` with `explanation.retrieval`
provenance. With no index, the explanation is identical minus those references.
