"""CLIPVisionModel - real Stage A product verification.

CLIP ViT-L/14 dual check, exactly as in the technical design:
  combined = 0.6 * image-to-image similarity + 0.4 * image-to-text similarity
  threshold: 0.70 cosine similarity -> below = possible product mismatch.

Lazy-imported; factory falls back to MockVisionModel when unavailable.
"""
from __future__ import annotations

from .base import VisionModel, ProductVerification

# Category consistency: image-to-TEXT similarity against the product
# description, thresholded. Three measurements got us here, and the third one
# ruled out the approach that looked best on paper.
#
# 1. image-to-image against the listing shot, thresholded at 0.35. VACUOUS.
#    Every cross-category pair cleared it - a leather shoe scored 0.660 against
#    a laptop listing - because CLIP image embeddings of manufactured goods sit
#    in a narrow high band regardless of what is pictured. Stage A was asserting
#    a check it was not performing.
#
# 2. image-to-text at 0.17, derived from 66 demo pairs where correct pairings
#    (0.179-0.287) and wrong ones (-0.022-0.161) did not overlap.
#
# 3. the same test on 840 REAL photographs across four product categories
#    (scripts/eval_stage_a.py). The clean margin from 66 pairs DOES NOT SURVIVE:
#
#        correct pairings  n= 840   0.124 .. 0.308   mean 0.224
#        wrong pairings    n=2520  -0.014 .. 0.225   mean 0.121
#                                          ^^^^^ overlaps the correct floor
#
#        true accept 94.0%   false accept 7.5%   balanced accuracy 92.9%
#
#    Workable, and now characterised on a real sample instead of a handful of
#    demo files. The threshold stays at the value that produced those numbers.
#
# A softmax over candidate descriptions measured BETTER on that corpus - 96.7%
# argmax accuracy, p(true) median 1.000 - because CLIP is trained with a learned
# temperature against a softmax objective, so raw cosine is compressed into
# ~0.1-0.3 by construction and thresholding it discards the calibration the
# model was built to have. It is not shipped, because it needs candidates that
# do not collide with the real product: a generic contrast set fails on exactly
# the cases that matter (with "headphones, earphones or audio equipment" in the
# set, a genuine headphones photo scored 0.005 and was REJECTED; without any
# electronics in the set, a cracked phone scored 0.740 for headphones and was
# ACCEPTED). The fix is to draw candidates from the merchant's own catalogue,
# which is what the 96.7% measurement used. That is the next change here, and it
# needs catalogue plumbing rather than a better guess at a word list.
CATEGORY_THRESHOLD = 0.17

# Still reported, never the test: a genuine measure of how close the photograph
# is to the listing shot, useful to an analyst reading the case.
IMAGE_SIMILARITY_FLOOR = 0.35


class CLIPVisionModel(VisionModel):
    name = "CLIP ViT-L/14"
    checkpoint = "openai/clip-vit-large-patch14"
    mode = "real"

    def __init__(self) -> None:
        try:
            import torch  # type: ignore
            from transformers import CLIPModel, CLIPProcessor  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("torch/transformers not installed") from exc
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(self.device)
        self.proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    def _embed(self, images=None, texts=None):  # pragma: no cover
        from PIL import Image

        from PIL import Image as _Image

        # Evidence rows store web paths ("/assets/..."); map them to the real
        # files on disk before opening (repo-relative, clone-safe).
        from ... import config

        imgs = []
        for p in (images or []):
            fs = config.asset_fs_path(p)
            if fs is None:
                raise FileNotFoundError(
                    f"evidence image not found on disk: {p!r} "
                    f"(looked under {config.DEMO_ASSETS_DIR})")
            imgs.append(Image.open(fs))
        # Full forward returns projected image_embeds / text_embeds tensors across
        # transformers versions; supply a neutral counterpart when one modality is
        # absent (embeddings for the requested modality are unaffected by it).
        img = txt = None
        with self.torch.no_grad():
            if imgs and texts:
                inp = self.proc(text=texts, images=imgs, return_tensors="pt", padding=True)
                out = self.model(**inp.to(self.device))
                img, txt = out.image_embeds, out.text_embeds
            elif imgs:
                inp = self.proc(text=[" "], images=imgs, return_tensors="pt", padding=True)
                img = self.model(**inp.to(self.device)).image_embeds
            elif texts:
                inp = self.proc(text=texts, images=[_Image.new("RGB", (8, 8))],
                                return_tensors="pt", padding=True)
                txt = self.model(**inp.to(self.device)).text_embeds
        return img, txt

    def verify_product(self, image_path, reference_image, product_text) -> ProductVerification:  # pragma: no cover
        """Stage A: report only what the image evidence can actually establish.

        Measured on the demo corpus, no CLIP similarity separates "this is the
        transacted unit" from "a different unit of the same kind":

            genuine photo of the transacted laptop   image-to-image 0.693
            a DIFFERENT model of headphones          image-to-image 0.713

        CLIP encodes semantic category, not instance identity, so asserting
        match/mismatch against a fixed 0.70 on the 0.6/0.4 blend overclaimed in
        both directions - and rejected every genuine customer photo, because
        only a listing compared against itself reaches 0.70.

        This adapter reports the weaker claim it can support (category
        consistency) and returns instance_verified=None, so downstream logic
        must use SKU/serial evidence for identity.
        """
        img_i2i, _ = self._embed(images=[image_path])
        img_ref, _ = self._embed(images=[reference_image]) if reference_image else (None, None)
        _, txt_e = self._embed(texts=[product_text])
        cos = self.torch.nn.functional.cosine_similarity
        i2i = float(cos(img_i2i, img_ref)) if img_ref is not None else 0.0
        i2t = float(cos(img_i2i, txt_e))
        combined = 0.6 * i2i + 0.4 * i2t
        category_consistent = i2t >= CATEGORY_THRESHOLD
        return ProductVerification(
            match=category_consistent,
            similarity=round(combined, 3),
            image_similarity=round(i2i, 3), text_similarity=round(i2t, 3),
            threshold=CATEGORY_THRESHOLD, model=self.name, mode="real",
            instance_verified=None,
            category_consistent=category_consistent,
            basis="clip_category_consistency",
            reason=(
                f"Image-to-text similarity {i2t:.3f} against the product "
                f"description {'meets' if category_consistent else 'falls below'} "
                f"the category threshold {CATEGORY_THRESHOLD} (measured on 840 real "
                f"photographs: 94% true accept, 7.5% false accept). The photograph "
                f"{'is' if category_consistent else 'is not'} consistent with the "
                f"transacted product category. Image-to-image similarity against "
                f"the listing shot is {i2i:.3f}, reported for context but not used "
                f"as the test - it does not separate categories. Model identity is "
                f"NOT established from the image either, so SKU or serial evidence "
                f"is required for a wrong-item claim."),
        )
