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

## Document and image reading via a hosted vision model (v1.3)

> **This is the one part of the system that is not offline-first.** Every stage
> still has a local fallback and no stage *requires* the network, but when
> `GEMINI_API_KEY` is set, evidence documents and photographs are read by a
> hosted model. `GET /api/system` reports `ai.document_reader`, and the startup
> preflight prints which reader is in force. Nothing claims a model read a
> document when it did not.

### The failure this fixes

A genuine merchant QC record, photographed at an angle, was refused three times
with *"this file does not read as any recognised document type"*.

RapidOCR was not the problem. It read the page at **0.977 confidence, 795
characters**. It returns detected boxes in *detection* order, and the title came
back as three fragments:

```
'CONTROL'      'QUALITY C'      'MERCHANT'      'RECORD - INTERNAL'
```

Document typing was a table of literal phrases (`fields.DOC_TYPES`) asking
whether `"quality control"` appeared in the joined text. After fragmentation it
did not - the joined string reads `CONTROL\nQUALITY C\nMERCHANT` - so the type
came back `None` and the document was rejected. **A hand-written keyword table
decided a document's identity and lost to line ordering.**

Typing is now a judgement the reader makes about the whole page, so it does not
depend on one hand-picked phrase surviving segmentation. Same file, after:

| | before | after |
|---|---|---|
| reader | RapidOCR | `gemini-3.6-flash` (vision) |
| transcription order | detection order | reading order |
| document type | `None` | `qc_record` |
| verdict | rejected | **accepted** |
| confidence | 0.977 (on fragments) | 0.98 |

### Two-stage image understanding

`models/vision/gemini_vision.py` answers the same two stages as CLIP, and is
kept **alongside** it rather than replacing it - the trained head is calibrated
on 9,959 labelled images and reports measured frequencies; the VLM reports a
judgement and can *read* a model number off a box.

* **Stage A - identity.** The handover recorded that **CLIP cannot establish
  product identity**: a different headphone model scored 0.713 against its
  listing while the genuine laptop scored 0.693. A model that reads "Samsung
  Galaxy A22" off the packaging can answer what an embedding distance cannot.
  It returns `cannot_tell` unless something actually identifies the model,
  because guessing `match` from a plausible shape is how the wrong item gets
  accepted as the right one.
* **Stage B - condition.** Whether the image can support a condition judgement
  at all, then damage, severity, type, and whether what is visible matches what
  the customer described.

Measured on this repo's demo assets, on the two cases the trained head gets
wrong:

| image | trained head | vision model |
|---|---|---|
| `ev_laptop_listing.jpg` (intact, closed) | `p(damaged)=0.918`, moderate | `cannot_tell` — "the laptop is shown completely closed" |
| `REJECT-a-printed-label.jpg` (barcode) | `p(damaged)=0.713` | `usable_as_condition_evidence: false` |

Where the two readers disagree about `damaged`, the disagreement is **recorded,
not resolved** (`analysis.disagreement`), and the case is a candidate for human
review. Neither reader overrides the other.

### Configuration

```bash
GEMINI_API_KEY=...            # absent -> RapidOCR + phrase matching, labelled as such
GEMINI_MODEL=gemini-3.6-flash
GEMINI_THINKING=low           # measured: default ~12.8s/call, "low" ~3.8s
```

Cost of the accuracy: a document read is **~17-19s** and an image read
**~17-31s**, against roughly a second for the local path.
