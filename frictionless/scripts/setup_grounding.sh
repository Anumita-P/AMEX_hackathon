#!/usr/bin/env bash
# One-shot setup for the grounding corpus + RAG index.
#
# Ordered so that each step's failure is informative on its own, and so the
# cheap CPU-only work (the rule index) completes even if you never install
# torch. Every step is idempotent: re-running skips what already exists.
#
#   bash scripts/setup_grounding.sh          # data + RAG index (no GPU needed)
#   bash scripts/setup_grounding.sh --full   # also fine-tune the vision models
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-.venv/bin/python}"
[ -x "$PY" ] || PY=python

echo "=== 1/4  grounding corpus (real damage imagery) ==="
if [ -f dataset_grounding/MANIFEST.json ]; then
  echo "    dataset_grounding/ already present - skipping download"
else
  "$PY" backend/app/models/vision/download_grounding_data.py \
        --cap-per-class 250 --intact-cap 0
fi

echo "=== 2/4  VQA supervision from the real labels ==="
"$PY" backend/app/models/vision/prepare_vqa_dataset.py

echo "=== 3/4  RAG rule index (CPU, ~1 min) ==="
"$PY" backend/app/rag/build_rule_index.py

if [ "${1:-}" = "--full" ]; then
  echo "=== 4/4  grounding the vision models (GPU recommended, 20-60 min) ==="
  "$PY" backend/app/models/vision/finetune_blip_vqa.py --epochs 3
  "$PY" backend/app/models/vision/train_damage_head.py
else
  echo "=== 4/4  SKIPPED - vision fine-tune ==="
  echo "    Stage B will run ZERO_SHOT and report that honestly."
  echo "    To ground it:  bash scripts/setup_grounding.sh --full"
fi

echo
echo "done. Verify with:  $PY -m pytest tests -q"
