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
#    Workable, and now characterised on a real sample instead of a handful of
#    demo files. Re-run with the shipped caption template, sweeping the cut:
#
#        cut    true accept   false accept   balanced
#        0.15      98.7%         19.8%         84.9%
#        0.16      97.0%         13.1%         89.4%
#        0.17      94.8%          8.3%         92.5%
#        0.18      90.6%          4.6%         94.2%   <-- adopted
#        0.19      86.5%          2.4%         94.8%
#        0.20      79.9%          1.0%         94.3%
#
# The two errors do not cost the same, and not in the direction that first looks
# obvious. A FALSE REJECT drops product_condition from ~+0.79 to +0.10, which
# pushes the case below the auto-decide bands and into ESCALATE - a human then
# looks at the photograph. A FALSE ACCEPT lets a photograph of something else
# count as the transacted product, and that path can reach AUTO_APPROVE, where
# money moves with no human in the loop. Escalation is a safety net for the
# first error; there is no net for the second.
#
# So the cut sits above the balanced-accuracy midpoint: 0.18 roughly halves
# false accepts (8.3% -> 4.6%) for four points of true accept, and the genuine
# photographs it turns away land in front of an analyst rather than being denied.
CATEGORY_THRESHOLD = 0.18

# CLIP's text encoder was trained on natural captions, so a bare catalogue name
# is out of distribution for it. Measured on a mixed set of seven real photos
# against their own product names and against a wrong one:
#
#     bare name              "Vivo V29 5G smartphone"                 i2t 0.151
#     captioned              "a photograph of a Vivo V29 5G ..."      i2t 0.161
#     generic               "a smartphone with a glass touchscreen"   i2t 0.215
#
# The bare name fell BELOW the threshold for a photograph that plainly shows the
# product - model numbers and marketing tokens dilute the embedding. This is the
# same trick already used by the classifier (a hypothesis template) and the
# relevance gate (natural prompts): give the encoder the shape of sentence it
# was trained on. Clean separations went 5/7 -> 6/7, worst-case margin
# -0.019 -> -0.005.
#
# It is an improvement, not a fix. On that harder set NO threshold separates
# cleanly, which is the same conclusion the 840-image evaluation reached.
PRODUCT_CAPTION = "a photograph of a {}"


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
        _, txt_e = self._embed(texts=[PRODUCT_CAPTION.format(product_text)])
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
                f"photographs: 91% true accept, 4.6% false accept). The photograph "
                f"{'is' if category_consistent else 'is not'} consistent with the "
                f"transacted product category. Image-to-image similarity against "
                f"the listing shot is {i2i:.3f}, reported for context but not used "
                f"as the test - it does not separate categories. Model identity is "
                f"NOT established from the image either, so SKU or serial evidence "
                f"is required for a wrong-item claim."),
        )
