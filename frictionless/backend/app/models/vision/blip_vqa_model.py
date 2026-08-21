"""BLIPVQADamageAssessmentModel — Stage B damage assessment via BLIP VQA Base.

    Salesforce/blip-vqa-base   (BlipProcessor + BlipForQuestionAnswering)

Chosen over BLIP-2 (OPT-2.7B) because the latter does not fit a 4 GB GPU.

Two measured defects in the previous revision are corrected here
(docs/RAG_GROUNDING.md §3):

D3  *Severity by substring match.*  The model was asked "Is the damage severe,
    moderate, or minor?" and the generated string was searched for those words.
    BLIP-VQA is a VQAv2 model: it answers from a closed vocabulary in one or
    two tokens and does not reliably answer a three-way choice. Measured on the
    demo corpus it returned ``'minor'`` for **every** image, including ones it
    had just called undamaged, and the fallback branch turned anything
    unparseable plus ``damaged=True`` into ``minor`` (0.33) — a 2.7x
    understatement against ``severe`` (0.90).

D2  *Fabricated confidence.*  ``confidence`` was the literal 0.75 on every
    image, and is multiplied into the refund calculation via
    ``scoring.strength_for_image``.

The fix is to stop parsing generated text and read the model's own
distribution. Every question is posed as a yes/no, which is what VQAv2 models
are good at, and the probability of "yes" is taken from the logits over the
first generated token. Severity becomes a graded quantity built from two
probabilities rather than a keyword lookup, and confidence becomes the model's
actual certainty. When the model is near-indifferent the adapter **abstains**
(``damaged=None``), which the decision engine already routes to a human.
"""
from __future__ import annotations

from .base import DamageAssessmentModel, DamageAssessment

CHECKPOINT = "Salesforce/blip-vqa-base"

# Below this margin from 0.5 the model is effectively guessing -> abstain.
ABSTAIN_BAND = 0.10


class BLIPVQADamageAssessmentModel(DamageAssessmentModel):
    name = "BLIP VQA Base (probability-scored)"
    checkpoint = CHECKPOINT
    mode = "real"

    def __init__(self) -> None:
        try:
            import torch  # type: ignore
            from transformers import BlipForQuestionAnswering, BlipProcessor  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("torch/transformers not installed") from exc
        self.torch = torch
        # Apple Silicon exposes MPS; the previous adapter checked only CUDA and
        # therefore ran on CPU on a Mac.
        self.device = ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available()
                       else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = BlipForQuestionAnswering.from_pretrained(
            CHECKPOINT, torch_dtype=dtype).to(self.device)
        self.proc = BlipProcessor.from_pretrained(CHECKPOINT)
        tok = self.proc.tokenizer
        self._yes = tok.convert_tokens_to_ids("yes")
        self._no = tok.convert_tokens_to_ids("no")

    # -- probability of "yes" for a yes/no question ---------------------------
    def _p_yes(self, image, question: str) -> float:  # pragma: no cover
        """P(yes) from the logits over the first generated answer token.

        Softmaxing only over the {yes, no} token pair keeps the number a
        genuine two-way probability rather than a mass spread over the whole
        vocabulary.
        """
        inputs = self.proc(images=image, text=question, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=2,
                                      return_dict_in_generate=True, output_scores=True)
        logits = out.scores[0][0]
        pair = self.torch.stack([logits[self._yes], logits[self._no]]).float()
        return float(self.torch.softmax(pair, dim=0)[0])

    def _answer(self, image, question: str) -> str:  # pragma: no cover
        inputs = self.proc(images=image, text=question, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=16)
        return self.proc.decode(out[0], skip_special_tokens=True).strip()

    def assess(self, image_path: str, product_type: str) -> DamageAssessment:  # pragma: no cover
        from PIL import Image

        from ... import config

        # Evidence rows store web paths ("/assets/..."); resolve to a real file
        # before opening. Single resolver, shared with the other adapters.
        fs = config.asset_fs_path(image_path)
        if fs is None:
            raise FileNotFoundError(
                f"evidence image not found on disk: {image_path!r} "
                f"(looked under {config.DEMO_ASSETS_DIR})")
        img = Image.open(fs).convert("RGB")

        p_damaged = self._p_yes(img, "Is the item damaged?")
        p_broken = self._p_yes(img, "Is the item broken or cracked?")
        p_severe = self._p_yes(img, "Is the item badly damaged?")
        p_product = self._p_yes(img, f"Is this a {product_type}?")
        description = self._answer(img, "What damage is visible on the item?")

        # Damage evidence: the plain question and the sharper one agree or they
        # do not; averaging keeps a single confident signal from carrying it.
        p_dmg = 0.5 * (p_damaged + p_broken)
        confidence = round(abs(p_dmg - 0.5) * 2, 3)      # 0 = coin flip, 1 = certain

        if abs(p_dmg - 0.5) < ABSTAIN_BAND:
            return DamageAssessment(
                damaged=None, description=description or "inconclusive",
                severity="unknown", severity_score=0.0,
                product_consistent=p_product >= 0.5, confidence=confidence,
                model=self.name, mode="real",
                answers={"note": "model is near-indifferent; abstained"},
                probabilities={"damaged": round(p_damaged, 3), "broken": round(p_broken, 3),
                               "severe": round(p_severe, 3), "is_product": round(p_product, 3)},
            )

        damaged = p_dmg >= 0.5
        if not damaged:
            severity, severity_score = "none", 0.0
        else:
            # Graded from the "badly damaged" probability rather than a keyword
            # lookup: continuous, monotonic, and traceable to a number.
            severity_score = round(min(0.95, p_dmg * (0.35 + 0.60 * p_severe)), 3)
            severity = ("severe" if severity_score >= 0.66
                        else "moderate" if severity_score >= 0.40 else "minor")

        return DamageAssessment(
            damaged=damaged, description=description or ("damage visible" if damaged else "no damage visible"),
            severity=severity, severity_score=severity_score,
            product_consistent=p_product >= 0.5, confidence=confidence,
            model=self.name, mode="real",
            answers={"description": description},
            probabilities={"damaged": round(p_damaged, 3), "broken": round(p_broken, 3),
                           "severe": round(p_severe, 3), "is_product": round(p_product, 3)},
        )
