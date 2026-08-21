"""BLIPVQADamageAssessmentModel - real Stage B damage assessment via BLIP VQA Base.

Replaces the previous BLIP-2 (OPT-2.7B) adapter, which was far too large for the
target 4 GB GPU. This adapter uses the much smaller, purpose-built VQA checkpoint:

    Salesforce/blip-vqa-base   (BlipProcessor + BlipForQuestionAnswering)

GROUNDING. Out of the box this checkpoint is zero-shot: it answers "is this
damaged?" from generic internet pretraining, having never specifically studied
cracked screens or dented parcels. When `finetune_blip_vqa.py` has produced a
checkpoint in `artifacts/blip_vqa_damage/`, this adapter loads it instead, and
its judgments are then anchored in real labelled photographs of damaged
products. Provenance says which of the two actually happened - `GROUNDED_VQA`
or `ZERO_SHOT` - so the UI can never claim grounding that did not occur.

The second sense of grounding, constraining free-text answers into the fixed
`{none, minor, moderate, severe}` schema the rule engine consumes, is enforced
by `vqa_questions.parse_severity` regardless of which checkpoint is loaded.

It preserves the existing :class:`DamageAssessmentModel` interface (``assess``) so the
rest of the pipeline is agnostic to which VQA implementation is loaded.

Memory strategy for a 4 GB GPU: prefer CUDA with fp16 when available (blip-vqa-base is
~0.5 GB in fp16 and fits comfortably); otherwise CPU fp32. No quantization / offloading.
"""
from __future__ import annotations

import json
from pathlib import Path

from .asset_paths import require as require_asset
from .base import DamageAssessmentModel, DamageAssessment
from .vqa_questions import (QUESTION_SET_VERSION, Q_DAMAGED, Q_DESCRIBE, Q_SEVERITY,
                            SEVERITY_SCORE, consistency_question, parse_severity)

CHECKPOINT = "Salesforce/blip-vqa-base"
FINETUNED_DIR = Path(__file__).parent / "artifacts" / "blip_vqa_damage"

# Zero-shot answers are plausible but unanchored, so they are reported at lower
# confidence than answers from a checkpoint fine-tuned on real damage imagery.
CONFIDENCE_ZERO_SHOT = 0.75
CONFIDENCE_GROUNDED = 0.82


def _finetuned_source() -> tuple[str, dict | None]:
    """Return (model source, finetune metadata) - the checkpoint if it exists."""
    if FINETUNED_DIR.exists() and (FINETUNED_DIR / "config.json").exists():
        meta_file = FINETUNED_DIR / "finetune_meta.json"
        meta = {}
        if meta_file.exists():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        return str(FINETUNED_DIR), meta
    return CHECKPOINT, None


class BLIPVQADamageAssessmentModel(DamageAssessmentModel):
    name = "BLIP VQA Base"
    checkpoint = CHECKPOINT
    mode = "real"

    # Class-level defaults so the adapter degrades to "ungrounded" rather than
    # raising AttributeError if it is constructed without __init__ (test
    # doubles do this to avoid loading ~2 GB of weights).
    grounded = False
    meta: dict = {}
    question_set_mismatch = False
    device = "cpu"

    def __init__(self) -> None:
        try:
            import torch  # type: ignore
            from transformers import BlipForQuestionAnswering, BlipProcessor  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("torch/transformers not installed") from exc

        src, meta = _finetuned_source()
        self.grounded = meta is not None
        self.meta = meta or {}
        self.checkpoint = src if self.grounded else CHECKPOINT
        if self.grounded:
            self.name = "BLIP VQA Base (grounded)"

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = BlipForQuestionAnswering.from_pretrained(src, torch_dtype=dtype).to(self.device)
        self.proc = BlipProcessor.from_pretrained(src)

        # A checkpoint trained against different question phrasing will not
        # transfer. Say so rather than silently degrading.
        trained_qs = self.meta.get("question_set_version")
        self.question_set_mismatch = bool(
            self.grounded and trained_qs and trained_qs != QUESTION_SET_VERSION)

    # ------------------------------------------------------------------ #
    def provenance(self) -> dict:
        """What actually backs this model's answers. Surfaced in the UI."""
        p = {
            "mode": "GROUNDED_VQA" if self.grounded else "ZERO_SHOT",
            "model": "blip-vqa-base" + (" (fine-tuned on real damage imagery)"
                                        if self.grounded else " (zero-shot, not fine-tuned)"),
            "device": self.device,
            "question_set_version": QUESTION_SET_VERSION,
        }
        if self.grounded:
            p.update({
                "grounding_data": self.meta.get("grounding_data"),
                "n_train_triplets": self.meta.get("n_train_triplets"),
                "n_val_triplets": self.meta.get("n_val_triplets"),
                "best_val_loss": self.meta.get("best_val_loss"),
            })
            if self.question_set_mismatch:
                p["warning"] = (
                    f"checkpoint was fine-tuned on question set "
                    f"{self.meta.get('question_set_version')}, runtime asks "
                    f"{QUESTION_SET_VERSION}; re-run finetune_blip_vqa.py")
        else:
            p["note"] = ("no fine-tuned checkpoint found - answers come from generic "
                         "pretraining, not from real damage imagery")
        return p

    def _ask(self, image, question: str) -> str:  # pragma: no cover
        inputs = self.proc(images=image, text=question, return_tensors="pt").to(self.device)
        if self.device == "cuda":
            inputs = {k: (v.half() if v.dtype == self.torch.float32 else v)
                      for k, v in inputs.items()}
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=32)
        return self.proc.decode(out[0], skip_special_tokens=True).strip()

    def assess(self, image_path: str, product_type: str) -> DamageAssessment:  # pragma: no cover
        from PIL import Image

        img = Image.open(require_asset(image_path)).convert("RGB")
        a1 = self._ask(img, Q_DAMAGED)
        a2 = self._ask(img, Q_DESCRIBE)
        a3 = self._ask(img, Q_SEVERITY)
        a4 = self._ask(img, consistency_question(product_type))

        damaged = "yes" in a1.lower()
        sev = parse_severity(a3, damaged)
        sev_score = SEVERITY_SCORE[sev]
        description = (a2 or a1) if damaged else "no visible damage"
        confidence = CONFIDENCE_GROUNDED if self.grounded else CONFIDENCE_ZERO_SHOT
        if self.question_set_mismatch:
            confidence = CONFIDENCE_ZERO_SHOT

        return DamageAssessment(
            damaged=damaged, description=description, severity=sev, severity_score=sev_score,
            product_consistent="yes" in a4.lower(), confidence=confidence,
            model=self.name, mode="real",
            answers={"Q1": a1, "Q2": a2, "Q3": a3, "Q4": a4},
            provenance=self.provenance(),
        )
