# models/

Local model weights directory (optional).

The prototype runs fully offline in **DEMO MODE** with deterministic inference,
so this folder is empty by default. When you enable real models
(`AI_MODE=real`, see `docs/MODEL_SETUP.md`), Hugging Face caches weights under
your user profile (`~/.cache/huggingface` on Linux/macOS,
`%USERPROFILE%\.cache\huggingface` on Windows) — not here.

If you prefer to keep weights inside the project (e.g. for an air-gapped demo
machine), download the three models into this folder and point the loader at
them via the `HF_HOME` / `TRANSFORMERS_CACHE` environment variables:

```powershell
# Windows PowerShell
$env:HF_HOME = "$PWD\models"
huggingface-cli download facebook/bart-large-mnli
huggingface-cli download openai/clip-vit-large-patch14
huggingface-cli download Salesforce/blip-vqa-base
```

Expected sizes: BART-MNLI ~1.6 GB · CLIP ViT-L/14 ~1.7 GB · BLIP VQA Base ~0.5 GB.

Grounding artefacts (produced locally, not downloaded) live in
`backend/app/models/vision/artifacts/`: `blip_vqa_damage/` (fine-tuned VQA
checkpoint) and `damage_head.joblib` (calibrated CLIP scoring head). Both are
optional - without them Stage B runs zero-shot and says so.

The model-adapter factories (`backend/app/models/classification/factory.py`,
`backend/app/models/vision/factory.py`) auto-detect what is available and fall
back to DEMO inference gracefully — the UI always reports which mode ran.
