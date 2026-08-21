"""CLIPVisionModel - real Stage A product verification.

CLIP ViT-L/14 dual check, exactly as in the technical design:
  combined = 0.6 * image-to-image similarity + 0.4 * image-to-text similarity
  threshold: 0.70 cosine similarity -> below = possible product mismatch.

Lazy-imported; factory falls back to MockVisionModel when unavailable.
"""
from __future__ import annotations

from .base import VisionModel, ProductVerification

# Category-consistency threshold on image-to-image similarity. Derived from the
# demo corpus (n=10): product photographs score 0.462-1.000 against their
# listing, an unrelated doorstep parcel scores 0.000. Set below the observed
# product floor. Re-derive whenever the reference corpus changes.
CATEGORY_THRESHOLD = 0.35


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
        category_consistent = i2i >= CATEGORY_THRESHOLD
        return ProductVerification(
            match=category_consistent,
            similarity=round(combined, 3),
            image_similarity=round(i2i, 3), text_similarity=round(i2t, 3),
            threshold=CATEGORY_THRESHOLD, model=self.name, mode="real",
            instance_verified=None,
            category_consistent=category_consistent,
            basis="clip_category_consistency",
            reason=(
                f"Image-to-image similarity {i2i:.3f} against the listing "
                f"{'meets' if category_consistent else 'falls below'} the category "
                f"threshold {CATEGORY_THRESHOLD}: the photograph "
                f"{'is' if category_consistent else 'is not'} consistent with the "
                f"transacted product category. Model identity is NOT established "
                f"from the image - CLIP separates categories, not individual units - "
                f"so SKU or serial evidence is required for a wrong-item claim."),
        )
