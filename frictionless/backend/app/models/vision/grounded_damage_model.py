"""GroundedDamageAssessmentModel - BLIP description + calibrated CLIP confidence.

This adapter composes the two grounded artefacts, each doing the job it is
actually good at:

    damaged? / severity / confidence   <- CLIP head (train_damage_head.py)
    damage description                 <- fine-tuned BLIP VQA (finetune_blip_vqa.py)
    the decision                       <- the rule engine, as always

Why split them. A generative VQA model can describe a crack well but has no
meaningful notion of its own certainty; sampling "severe" tells you nothing
about how often it is right. The CLIP head is a calibrated probability model
fitted on held-out data, so its 0.82 is a measured frequency. Taking the number
from the calibrated model and the words from the generative one gives an
explanation that reads well AND a confidence that survives scrutiny.

Degradation is explicit and honest at every step:
  - No CLIP head artefact -> falls back to the BLIP adapter alone, and
    provenance reports GROUNDED_VQA or ZERO_SHOT accordingly.
  - No BLIP checkpoint    -> descriptions come from the zero-shot base model
    and provenance says so.
Nothing here ever reports GROUNDED unless the artefact was really loaded.

Registered by `factory.py` ahead of the plain BLIP adapter whenever
`damage_head.joblib` exists.
"""
from __future__ import annotations

import json
from pathlib import Path

from .asset_paths import require as require_asset
from .base import DamageAssessment, DamageAssessmentModel
from .blip_vqa_model import BLIPVQADamageAssessmentModel
from .vqa_questions import SEVERITY_SCORE

ARTIFACTS = Path(__file__).parent / "artifacts"
HEAD_FILE = ARTIFACTS / "damage_head.joblib"
REPORT_FILE = Path(__file__).resolve().parents[4] / "evaluation" / "damage_head_report.json"


def _as_embedding(out):
    """Normalise CLIP's image-feature return across transformers versions.

    Older releases return a plain tensor from `get_image_features`; 5.x returns
    a BaseModelOutputWithPooling whose `pooler_output` holds the projected
    embedding. Accept either rather than pinning the library version.
    """
    if hasattr(out, "pooler_output"):
        return out.pooler_output
    if hasattr(out, "image_embeds"):
        return out.image_embeds
    return out


class GroundedDamageAssessmentModel(DamageAssessmentModel):
    name = "CLIP damage head + BLIP VQA (grounded)"
    checkpoint = "damage_head.joblib + blip-vqa-base"
    mode = "real"

    def __init__(self) -> None:
        if not HEAD_FILE.exists():
            raise RuntimeError(f"no calibrated damage head at {HEAD_FILE}")

        import joblib
        import torch

        from .clip_model import CHECKPOINT as CLIP_CHECKPOINT, get_clip_backbone

        bundle = joblib.load(HEAD_FILE)
        self.binary = bundle["binary"]
        self.severity = bundle["severity"]
        self.severities = bundle["severities"]
        clip_name = bundle.get("clip_model", CLIP_CHECKPOINT)
        if clip_name != CLIP_CHECKPOINT:
            # The head's features come from a specific backbone; scoring against
            # a different one would silently produce garbage probabilities.
            raise RuntimeError(
                f"damage head was fitted on {clip_name} but Stage A loads "
                f"{CLIP_CHECKPOINT}; retrain the head or align the checkpoints")

        self.torch = torch
        # Reuse Stage A's CLIP rather than loading a second copy: same weights,
        # and two of them will not fit alongside BLIP and BART on a 6 GB card.
        self.clip, self.clip_proc, self.device = get_clip_backbone()
        self.clip_name = clip_name

        # The describer is optional; a missing BLIP must not disable scoring.
        # Record WHY it is missing - a silently absent describer looks identical
        # to a working one that found no damage.
        self.describer_error = None
        try:
            self.describer = BLIPVQADamageAssessmentModel()
        except Exception as exc:
            self.describer = None
            self.describer_error = f"{type(exc).__name__}: {exc}"

        self.report = {}
        if REPORT_FILE.exists():
            try:
                self.report = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
            except Exception:
                self.report = {}

    # ------------------------------------------------------------------ #
    def _embed(self, img):
        inputs = self.clip_proc(images=[img], return_tensors="pt")
        target = next(self.clip.parameters()).dtype
        inputs = {k: (v.to(self.device, target) if v.is_floating_point()
                      else v.to(self.device)) for k, v in inputs.items()}
        with self.torch.no_grad():
            feats = _as_embedding(self.clip.get_image_features(**inputs))
        feats = feats / feats.norm(dim=-1, keepdim=True)
        # The head was fitted on fp32 features; cast back before scoring.
        return feats.float().cpu().numpy()

    def provenance(self) -> dict:
        desc = self.describer.provenance() if self.describer else {
            "mode": "UNAVAILABLE", "model": "no VQA describer loaded"}
        return {
            "mode": "GROUNDED_CALIBRATED",
            "model": f"calibrated CLIP head ({self.clip_name}) + {desc.get('model')}",
            "score_source": "calibrated logistic head on frozen CLIP embeddings",
            "description_source": desc.get("mode"),
            "describer_error": self.describer_error,
            "device": self.device,
            "calibration": {
                "binary_accuracy": self.report.get("binary_accuracy"),
                "binary_brier_score": self.report.get("binary_brier_score"),
                "severity_accuracy": self.report.get("severity_accuracy"),
                "n_val": self.report.get("n_val"),
            },
        }

    def assess(self, image_path: str, product_type: str) -> DamageAssessment:  # pragma: no cover
        from PIL import Image

        img = Image.open(require_asset(image_path)).convert("RGB")
        x = self._embed(img)

        p_damaged = float(self.binary.predict_proba(x)[0, 1])
        damaged = p_damaged >= 0.5
        # Confidence in the ASSERTED class, not always in "damaged".
        confidence = round(p_damaged if damaged else 1.0 - p_damaged, 3)

        if damaged:
            sev = self.severities[int(self.severity.predict(x)[0])]
            if sev == "none":            # heads disagree; trust the calibrated one
                sev = "minor"
        else:
            sev = "none"

        answers, product_consistent, blip = {}, True, None
        if self.describer is not None:
            blip = self.describer.assess(image_path, product_type)
            answers = blip.answers
            product_consistent = blip.product_consistent

        # Reconcile the two models. They answer the same question by different
        # means, so they can disagree - and when they do, the honest output is
        # "uncertain", not a confident-looking record that contradicts itself.
        # Taking `damaged` from one model and the description from the other
        # produces damaged=True beside "no visible damage": worse than either
        # model alone, because it reads as decisive and is not.
        agreement = "no_describer" if blip is None else (
            "agree" if bool(blip.damaged) == damaged else "disagree")

        if agreement == "disagree":
            # Pull confidence toward the decision boundary and refuse to assert
            # a severity the evidence does not support. The rule engine reads
            # the lowered strength and routes to a human, which is the correct
            # outcome for a genuinely ambiguous image.
            confidence = round(min(confidence, 0.55), 3)
            if damaged:
                sev = "minor" if sev in ("severe", "moderate") else sev
                description = ("possible damage; the visual description could not "
                               "be confirmed by the second model")
            else:
                description = "no visible damage"
        elif damaged:
            description = blip.description if blip else f"visible {sev} damage"
        else:
            description = "no visible damage"

        prov = self.provenance()
        prov["model_agreement"] = agreement
        if blip is not None:
            prov["clip_head_says_damaged"] = damaged
            prov["blip_says_damaged"] = bool(blip.damaged)

        return DamageAssessment(
            damaged=damaged, description=description, severity=sev,
            severity_score=SEVERITY_SCORE[sev], product_consistent=product_consistent,
            confidence=confidence, model=self.name, mode="real",
            answers=answers, provenance=prov,
        )
