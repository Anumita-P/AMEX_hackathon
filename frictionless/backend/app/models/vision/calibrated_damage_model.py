"""CalibratedDamageAssessmentModel — Stage B via a trained probability head.

Source and licence
------------------
The scoring head is ``damage_head.joblib`` from
``AmexHack/frictionless-dispute-ai``, trained by Sayantika on
``AmexHack/frictionless-damage-corpus``: 3,205 REAL photographs with human
labels (phones, laptops, parcels, plus MVTec wood and electronic components).

    LICENCE: CC BY-NC-SA 4.0 - NON-COMMERCIAL, share-alike.
    The corpus includes MVTec AD, which is CC BY-NC-SA, and share-alike
    propagates to the merged corpus and to anything trained on it. A bank
    cannot ship weights under this licence. The other three sources
    (Apache-2.0 / CC BY 4.0) are commercially usable, so a clean rebuild
    means retraining with the MVTec classes excluded (wood_*, bent_lead,
    cut_lead, damaged_case, misplaced). Until that is done this adapter is
    for evaluation only.

Why a trained head rather than zero-shot prompts
------------------------------------------------
Zero-shot severity produces a softmax over prompts a developer wrote. It looks
like a probability but nothing was ever fitted, so 0.80 does not mean "right
four times in five". This head is a classifier fitted on held-out real data and
reports measured performance:

    binary (damaged / not)   87.8% accuracy, Brier 0.103, n = 638 held out
    severity (4-class)       75.2% accuracy
    weakest class            'minor' (precision 0.487, f1 0.573)

Known domain gap - state this, do not hide it
---------------------------------------------
The head learned from real photographs. Scored against this repository's
AI-GENERATED demo assets it gets roughly 2 of 7, while zero-shot prompting gets
4 of 7. That is not evidence zero-shot is better; it is a distribution
mismatch, and real customers submit real photographs. On the distribution that
matters the head is the measured winner and the zero-shot approach is unmeasured.

The relevance gate in front of it matters for the same reason: asked about a
printed label the head answers p(damaged)=0.713, because a severity model must
answer something. The gate removes the question instead of tuning the answer.
"""
from __future__ import annotations

import os
from pathlib import Path

from .base import DamageAssessment, DamageAssessmentModel

REPO = "AmexHack/frictionless-dispute-ai"
HEAD_PATH = "backend/app/models/vision/artifacts/damage_head.joblib"
CLIP_CHECKPOINT = "openai/clip-vit-large-patch14"

# Locally retrained head with the MVTec classes removed. Preferred when present:
# it is commercially usable AND measurably better, because MVTec is industrial
# wood and transistor imagery - off-domain for consumer e-commerce disputes, so
# excluding it removed noise rather than signal.
#
#                      clean (no MVTec)   original (with MVTec)
#   binary accuracy        0.9045              0.8777
#   brier score            0.0706              0.1030
#   severity accuracy      0.8010              0.7524
#   licence            Apache-2.0 / CC BY 4.0   CC BY-NC-SA (unshippable)
# Preference order. The unified head is trained across phone, laptop, luggage,
# footwear and parcel; the clean head only on phones/laptops/parcels.
#
#                     unified    clean     original
#   binary accuracy    0.9572   0.9045     0.8777
#   brier score        0.0354   0.0706     0.1030
#   severity accuracy  0.8257   0.8010     0.7524
#   held-out n          1,658      618        638
UNIFIED_HEAD = Path(__file__).parent / "artifacts" / "damage_head_unified.joblib"
CLEAN_HEAD = Path(__file__).parent / "artifacts" / "damage_head_clean.joblib"

# Falling back to the NON-COMMERCIAL head stays opt-in, never a silent default.
ENABLE_ENV = "USE_CALIBRATED_DAMAGE_HEAD"

SEVERITY_SCORE = {"none": 0.0, "minor": 0.33, "moderate": 0.66, "severe": 0.90}


def is_enabled() -> bool:
    """The clean head needs no opt-in; the non-commercial one does."""
    return (UNIFIED_HEAD.exists() or CLEAN_HEAD.exists()
            or os.environ.get(ENABLE_ENV, "").lower() in ("1", "true", "yes"))


class CalibratedDamageAssessmentModel(DamageAssessmentModel):
    name = "CLIP damage head (trained, calibrated)"
    checkpoint = "damage_head.joblib"
    mode = "real"
    licence = "CC BY-NC-SA 4.0 (non-commercial)"

    def __init__(self) -> None:
        if not is_enabled():
            raise RuntimeError(
                f"no commercially-clean head at {CLEAN_HEAD}; the fallback head is "
                f"non-commercially licensed - set {ENABLE_ENV}=1 to opt in, or run "
                f"scripts/train_clean_damage_head.py")
        try:
            import joblib
            import torch
            from huggingface_hub import hf_hub_download
            from transformers import CLIPModel, CLIPProcessor
        except Exception as exc:                                # pragma: no cover
            raise RuntimeError(f"dependencies unavailable: {exc}") from exc

        if UNIFIED_HEAD.exists():
            bundle = joblib.load(UNIFIED_HEAD)
            self.licence = bundle.get("licence", "permissive sources")
            self.products = bundle.get("products", [])
            self.name = "CLIP damage head (unified, multi-product)"
            self.checkpoint = "damage_head_unified.joblib"
        elif CLEAN_HEAD.exists():
            bundle = joblib.load(CLEAN_HEAD)
            self.licence = bundle.get("licence", "commercially usable")
            self.name = "CLIP damage head (retrained, commercially clean)"
            self.checkpoint = "damage_head_clean.joblib"
        else:
            bundle = joblib.load(hf_hub_download(REPO, HEAD_PATH))
        fitted_on = bundle.get("clip_model", CLIP_CHECKPOINT)
        if fitted_on != CLIP_CHECKPOINT:
            # Features from a different backbone would score as noise, silently.
            raise RuntimeError(
                f"head was fitted on {fitted_on}, this adapter loads "
                f"{CLIP_CHECKPOINT}")
        self.binary = bundle["binary"]
        self.severity = bundle["severity"]
        self.severities = bundle["severities"]

        self.torch = torch
        self.device = ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(CLIP_CHECKPOINT).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(CLIP_CHECKPOINT)

    def _features(self, img):                                   # pragma: no cover
        inputs = self.proc(images=[img], return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model.get_image_features(**inputs)
        # transformers 4.x returns a tensor; 5.x an output object.
        emb = getattr(out, "pooler_output", None)
        if emb is None:
            emb = getattr(out, "image_embeds", out)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb.float().cpu().numpy()

    def embed_image(self, image_path: str):                     # pragma: no cover
        """L2-normalised CLIP vector, so reference retrieval can reuse this load."""
        from PIL import Image

        from ... import config
        fs = config.asset_fs_path(image_path)
        if fs is None:
            return None
        return self._features(Image.open(fs).convert("RGB")).ravel()

    def assess(self, image_path: str, product_type: str) -> DamageAssessment:  # pragma: no cover
        from PIL import Image

        from ... import config
        fs = config.asset_fs_path(image_path)
        if fs is None:
            raise FileNotFoundError(f"evidence image not found on disk: {image_path!r}")
        img = Image.open(fs).convert("RGB")
        X = self._features(img)

        p_damaged = float(self.binary.predict_proba(X)[0][1])
        # The two heads disagree on label encoding: the original returns an
        # index into `severities`, the locally retrained one returns the label
        # string directly. Accept either rather than pinning the adapter to one
        # trainer's convention.
        raw = self.severity.predict(X)[0]
        try:
            sev_label = self.severities[int(raw)]
        except (TypeError, ValueError):
            sev_label = str(raw)
        damaged = p_damaged >= 0.5
        if not damaged:
            sev_label = "none"
        score = SEVERITY_SCORE.get(sev_label, 0.0)

        # Confidence is how far the fitted probability sits from a coin flip.
        # Unlike a prompt softmax this is anchored to measured frequencies:
        # the head's Brier score on held-out data is 0.103.
        confidence = round(abs(p_damaged - 0.5) * 2, 3)

        return DamageAssessment(
            damaged=damaged,
            description=(f"trained damage head: {sev_label} "
                         f"(p(damaged)={p_damaged:.3f})"),
            severity=sev_label, severity_score=score,
            product_consistent=True, confidence=confidence,
            model=self.name, mode="real",
            answers={"licence": self.licence,
                     "trained_on": "3205 real photographs (AmexHack corpus)"},
            probabilities={"damaged": round(p_damaged, 3), "severity": sev_label},
        )
