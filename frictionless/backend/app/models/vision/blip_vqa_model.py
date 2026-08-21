"""BLIPVQADamageAssessmentModel - real Stage B damage assessment via BLIP VQA Base.

Replaces the previous BLIP-2 (OPT-2.7B) adapter, which was far too large for the
target 4 GB GPU. This adapter uses the much smaller, purpose-built VQA checkpoint:

    Salesforce/blip-vqa-base   (BlipProcessor + BlipForQuestionAnswering)

It preserves the existing :class:`DamageAssessmentModel` interface (``assess``) so the
rest of the pipeline is agnostic to which VQA implementation is loaded.

Memory strategy for a 4 GB GPU: prefer CUDA with fp16 when available (blip-vqa-base is
~0.5 GB in fp16 and fits comfortably); otherwise CPU fp32. No quantization / offloading.
"""
from __future__ import annotations

from .base import DamageAssessmentModel, DamageAssessment

CHECKPOINT = "Salesforce/blip-vqa-base"


class BLIPVQADamageAssessmentModel(DamageAssessmentModel):
    name = "BLIP VQA Base"
    checkpoint = CHECKPOINT
    mode = "real"

    def __init__(self) -> None:
        try:
            import torch  # type: ignore
            from transformers import BlipForQuestionAnswering, BlipProcessor  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("torch/transformers not installed") from exc
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = BlipForQuestionAnswering.from_pretrained(CHECKPOINT, torch_dtype=dtype).to(self.device)
        self.proc = BlipProcessor.from_pretrained(CHECKPOINT)

    def _ask(self, image, question: str) -> str:  # pragma: no cover
        inputs = self.proc(images=image, text=question, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=32)
        return self.proc.decode(out[0], skip_special_tokens=True).strip()

    def assess(self, image_path: str, product_type: str) -> DamageAssessment:  # pragma: no cover
        from PIL import Image

        from ... import config

        fs = config.asset_fs_path(image_path)
        if fs is None:
            raise FileNotFoundError(
                f"evidence image not found on disk: {image_path!r} "
                f"(looked under {config.DEMO_ASSETS_DIR})")
        img = Image.open(fs).convert("RGB")
        a1 = self._ask(img, "Is the item damaged?")
        a2 = self._ask(img, "What type of damage is visible on the item?")
        a3 = self._ask(img, "Is the damage severe, moderate, or minor?")
        a4 = self._ask(img, f"Is this a {product_type}?")

        damaged = "yes" in a1.lower()
        low = a3.lower()
        sev = ("severe" if "severe" in low
               else "moderate" if "moderate" in low
               else "minor" if ("minor" in low or damaged) else "none")
        if not damaged:
            sev = "none"
        sev_score = {"none": 0.0, "minor": 0.33, "moderate": 0.66, "severe": 0.9}[sev]
        return DamageAssessment(
            damaged=damaged, description=a2 or a1, severity=sev, severity_score=sev_score,
            product_consistent="yes" in a4.lower(), confidence=0.75,
            model=self.name, mode="real",
            answers={"Q1": a1, "Q2": a2, "Q3": a3, "Q4": a4},
        )
