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
