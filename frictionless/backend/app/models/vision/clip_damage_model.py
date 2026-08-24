"""CLIPZeroShotDamageModel — Stage B damage assessment by zero-shot classification.

Why this replaces BLIP-VQA as the source of the damage *numbers*
(docs/RAG_GROUNDING.md §3):

BLIP-VQA-base was measured on the demo corpus with its own answer
probabilities read directly from the logits, so the test was as favourable as
the model allows. Its P(damaged) came out **anti-correlated with the truth**:

    cracked laptop screen (severe)   P(damaged) = 0.343   -> "not damaged"
    undamaged retail packaging       P(damaged) = 0.970   -> "damaged"
    undamaged headphones             P(damaged) = 0.898
    a printed SKU label              P(damaged) = 0.961

That is not a prompting problem. BLIP-VQA-base is a VQAv2 model with a closed
answer vocabulary; damage assessment is out of its competence, and no amount of
question rewriting recovers it.

CLIP zero-shot classification is a better-matched tool for the same job, and
the separation on the quantity that actually drives the refund is clean:

    cracked laptop screen            P(severe) = 0.884
    every other demo image           P(severe) <= 0.087

Four classes rather than three: a fourth "not a product-condition photograph"
bucket absorbs catalogue renders, label close-ups and doorstep parcels, which
otherwise collect spurious "minor damage" mass. When that class wins, the
adapter **abstains** (``damaged=None``) — the decision engine already routes an
inconclusive damage assessment to a human.

Confidence is the top-vs-runner-up margin over the four classes: a measured
quantity, replacing the literal 0.75 that the previous adapter multiplied into
the refund calculation.

Honest limits: calibrated on 8 demo images. The prompt set is a hand-written
zero-shot classifier, not a trained one, and the next step is to replace the
class prompts with k-NN over a labelled reference corpus (Phase 4 of the plan),
which gives per-prediction exemplar citations an analyst can inspect.
"""
from __future__ import annotations

from .base import DamageAssessmentModel, DamageAssessment

CHECKPOINT = "openai/clip-vit-large-patch14"

SEVERE, MINOR, NONE, OTHER = "severe", "minor", "none", "other"
CLASSES = (SEVERE, MINOR, NONE, OTHER)

# Minimum winning probability; below this the four classes are too close to
# call and the adapter abstains rather than guessing.
MIN_TOP_PROB = 0.40


def class_prompts(product_type: str) -> list[str]:
    pt = product_type or "product"
    return [
        f"a close-up photograph of a {pt} that is badly damaged, with a cracked or shattered or broken part",
        f"a close-up photograph of a {pt} with slight cosmetic damage, a scratch, scuff or small dent",
        f"a close-up photograph of an intact undamaged {pt} in perfect working condition",
        "a product catalogue render, a printed label or barcode, or a sealed parcel on a doorstep",
    ]


class CLIPZeroShotDamageModel(DamageAssessmentModel):
    name = "CLIP ViT-L/14 (zero-shot damage)"
    checkpoint = CHECKPOINT
    mode = "real"

    def __init__(self) -> None:
        try:
            import torch  # type: ignore
            from transformers import CLIPModel, CLIPProcessor  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("torch/transformers not installed") from exc
        self.torch = torch
        self.device = ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available()
                       else "cpu")
        self.model = CLIPModel.from_pretrained(CHECKPOINT).to(self.device)
        self.proc = CLIPProcessor.from_pretrained(CHECKPOINT)

    def embed_image(self, image_path: str):  # pragma: no cover
        """L2-normalised CLIP image vector, for reference-library retrieval.

        Reuses the model already loaded for Stage B rather than loading a second
        copy. Uses the full forward's `image_embeds`: across transformers
        versions `get_image_features` returns either a tensor or a pooled output
        whose size does not match the visual projection, whereas this call is
        stable everywhere this repo runs.
        """
        from PIL import Image

        from ... import config

        fs = config.asset_fs_path(image_path)
        if fs is None:
            return None
        img = Image.open(fs).convert("RGB")
        inputs = self.proc(text=[" "], images=[img], return_tensors="pt",
                           padding=True).to(self.device)
        with self.torch.no_grad():
            emb = self.model(**inputs).image_embeds
        emb = self.torch.nn.functional.normalize(emb, dim=-1)
        return emb.cpu().numpy().ravel()

    def assess(self, image_path: str, product_type: str) -> DamageAssessment:  # pragma: no cover
        from PIL import Image

        from ... import config

        fs = config.asset_fs_path(image_path)
        if fs is None:
            raise FileNotFoundError(
                f"evidence image not found on disk: {image_path!r} "
                f"(looked under {config.DEMO_ASSETS_DIR})")
        img = Image.open(fs).convert("RGB")

        prompts = class_prompts(product_type)
        inputs = self.proc(text=prompts, images=[img], return_tensors="pt",
                           padding=True).to(self.device)
        with self.torch.no_grad():
            out = self.model(**inputs)
        probs = self.torch.softmax(out.logits_per_image[0], dim=0).tolist()
        p = dict(zip(CLASSES, (round(x, 3) for x in probs)))

        order = sorted(range(4), key=lambda i: -probs[i])
        top, second = CLASSES[order[0]], CLASSES[order[1]]
        p_top, p_second = probs[order[0]], probs[order[1]]
        confidence = round(p_top / (p_top + p_second), 3) if (p_top + p_second) else 0.0

        # Abstain: either the image is not a product-condition photograph, or
        # no class is clearly ahead.
        if top == OTHER or p_top < MIN_TOP_PROB:
            return DamageAssessment(
                damaged=None,
                description=("image does not appear to be a product-condition photograph"
                             if top == OTHER else "damage assessment inconclusive"),
                severity="unknown", severity_score=0.0,
                product_consistent=(top != OTHER), confidence=confidence,
                model=self.name, mode="real",
                answers={"top_class": top, "runner_up": second,
                         "note": "abstained; routed for human assessment"},
                probabilities=p,
            )

        damaged = top in (SEVERE, MINOR)
        # Continuous score: a confident "severe" approaches the 0.90 anchor the
        # scoring engine expects; "minor" contributes at roughly a third of it.
        severity_score = round(min(0.95, 0.90 * p[SEVERE] + 0.30 * p[MINOR]), 3)
        severity = top if damaged else NONE
        if not damaged:
            severity_score = 0.0

        return DamageAssessment(
            damaged=damaged,
            description=(f"zero-shot condition assessment: {severity} "
                         f"(p={p_top:.2f}, runner-up {second} p={p_second:.2f})"),
            severity=severity, severity_score=severity_score,
            product_consistent=True, confidence=confidence,
            model=self.name, mode="real",
            answers={"top_class": top, "runner_up": second},
            probabilities=p,
        )
