"""CLIPVisionModel - real Stage A product verification.

CLIP ViT-L/14 dual check. Image-to-image and image-to-text similarity are
thresholded SEPARATELY (see verify_product) because they live on different
scales; thresholds are in configuration/decision.yaml under `vision`.

Lazy-imported; factory falls back to MockVisionModel when unavailable.
"""
from __future__ import annotations

from ... import config
from .asset_paths import resolve as resolve_asset
from .base import VisionModel, ProductVerification

CHECKPOINT = "openai/clip-vit-large-patch14"

# One CLIP backbone per process, shared by Stage A (product verification) and
# the grounded damage head. They are the same weights; loading two copies costs
# ~1.7 GB of VRAM for nothing and, alongside BLIP and BART, overflows a 6 GB
# card. `_backbone` holds (model, processor, device).
_backbone: tuple | None = None


def get_clip_backbone():
    """Load CLIP once and hand the same instance to every caller."""
    global _backbone
    if _backbone is not None:
        return _backbone
    import torch  # type: ignore
    from transformers import CLIPModel, CLIPProcessor  # type: ignore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # fp16 on GPU halves the footprint; CLIP similarity is comparison-based and
    # is not meaningfully affected at this precision.
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = CLIPModel.from_pretrained(CHECKPOINT, torch_dtype=dtype).to(device).eval()
    proc = CLIPProcessor.from_pretrained(CHECKPOINT)
    _backbone = (model, proc, device)
    return _backbone


def reset_backbone() -> None:
    """Drop the cached backbone (tests / explicit teardown)."""
    global _backbone
    _backbone = None


class CLIPVisionModel(VisionModel):
    name = "CLIP ViT-L/14"
    checkpoint = "openai/clip-vit-large-patch14"
    mode = "real"

    def __init__(self) -> None:
        try:
            import torch  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("torch/transformers not installed") from exc
        self.torch = torch
        self.model, self.proc, self.device = get_clip_backbone()

    def _cast(self, inputs):  # pragma: no cover
        """Move to device and match the backbone dtype (fp16 on GPU).

        Tolerates model objects that do not expose `parameters()` - test
        doubles, and any future wrapper - by skipping the dtype match rather
        than raising. Device placement still happens; only the fp16 cast is
        skipped, which is exactly the right degradation.
        """
        try:
            target = next(self.model.parameters()).dtype
        except (AttributeError, StopIteration, TypeError):
            target = None
        if target is None:
            return {k: (v.to(self.device) if hasattr(v, "to") else v)
                    for k, v in inputs.items()}
        return {k: (v.to(self.device, target) if v.is_floating_point()
                    else v.to(self.device)) for k, v in inputs.items()}

    def _embed(self, images=None, texts=None):  # pragma: no cover
        from PIL import Image

        from PIL import Image as _Image

        # Stored asset paths are URL paths (/assets/...), not filesystem paths.
        imgs = [Image.open(resolve_asset(p) or p) for p in (images or [])]
        # Full forward returns projected image_embeds / text_embeds tensors across
        # transformers versions; supply a neutral counterpart when one modality is
        # absent (embeddings for the requested modality are unaffected by it).
        img = txt = None
        with self.torch.no_grad():
            if imgs and texts:
                inp = self.proc(text=texts, images=imgs, return_tensors="pt", padding=True)
                out = self.model(**self._cast(inp))
                img, txt = out.image_embeds, out.text_embeds
            elif imgs:
                inp = self.proc(text=[" "], images=imgs, return_tensors="pt", padding=True)
                img = self.model(**self._cast(inp)).image_embeds
            elif texts:
                inp = self.proc(text=texts, images=[_Image.new("RGB", (8, 8))],
                                return_tensors="pt", padding=True)
                txt = self.model(**self._cast(inp)).text_embeds
        return img, txt

    def verify_product(self, image_path, reference_image, product_text) -> ProductVerification:  # pragma: no cover
        """Stage A: does this photo show the product from the transaction?

        The two similarities are NOT on the same scale and must not be averaged.
        Image-to-image cosine runs ~0.45-0.80 for real product photos, while
        CLIP's image-to-text cosine is inherently compressed into ~0.09-0.25 -
        a property of the contrastive objective, not a weak match. Blending them
        60/40 and testing against 0.70 made the threshold unreachable: the
        listing image scored only 0.702 against ITSELF, so every genuine photo
        failed verification, and Stage B results were silently demoted to
        "supplementary" for the whole corpus.

        So each signal is thresholded on its own scale (both values live in
        configuration/decision.yaml). `similarity` reports the image-to-image
        cosine, which is the meaningful, comparable number.
        """
        if resolve_asset(image_path) is None:
            raise FileNotFoundError(f"evidence asset not found on disk: {image_path!r}")
        img_i2i, _ = self._embed(images=[image_path])
        ref = resolve_asset(reference_image)
        img_ref, _ = self._embed(images=[ref]) if ref else (None, None)
        _, txt_e = self._embed(texts=[product_text])
        cos = self.torch.nn.functional.cosine_similarity
        i2i = float(cos(img_i2i, img_ref)) if img_ref is not None else 0.0
        i2t = float(cos(img_i2i, txt_e))

        cfg = config.decision_config().get("vision", {})
        t_img = float(cfg.get("clip_image_similarity_threshold", 0.60))
        t_txt = float(cfg.get("clip_text_similarity_threshold", 0.12))

        # PRIMARY signal: relative category agreement. Raw cosine is not
        # discriminative here, so the deciding test is whether the customer's
        # photo and the merchant's listing land on the same product category.
        cat_cust, p_cust = self._category(image_path, cfg)
        cat_ref, p_ref = self._category(ref, cfg) if ref else (None, 0.0)
        t_cat = float(cfg.get("clip_category_confidence", 0.50))

        if cat_ref and cat_cust and min(p_cust, p_ref) >= t_cat:
            match = cat_cust == cat_ref
            reason = (f"Product category: photo reads as '{cat_cust}' ({p_cust:.2f}), "
                      f"listing as '{cat_ref}' ({p_ref:.2f}) - "
                      f"{'consistent' if match else 'MISMATCH'}. "
                      f"Image-to-image cosine {i2i:.3f} (secondary). "
                      f"Note: category-level check; it cannot distinguish two "
                      f"different models within the same category.")
        elif img_ref is not None:
            # Category call was not confident enough to rely on; fall back to
            # the (weaker) raw-similarity test and say that is what happened.
            match = i2i >= t_img and i2t >= t_txt
            reason = (f"Category inconclusive; fell back to raw similarity "
                      f"i2i {i2i:.3f} (threshold {t_img}), text {i2t:.3f} "
                      f"(threshold {t_txt}). Weaker basis.")
        else:
            match = i2t >= t_txt
            reason = (f"No reference image; text-only consistency {i2t:.3f} "
                      f"(threshold {t_txt}). Weakest basis.")

        return ProductVerification(
            match=match, similarity=round(i2i if img_ref is not None else i2t, 3),
            image_similarity=round(i2i, 3), text_similarity=round(i2t, 3),
            threshold=t_img, model=self.name, mode="real", reason=reason,
        )

    def _category(self, image_path, cfg) -> tuple[str | None, float]:  # pragma: no cover
        """Zero-shot product category for one image: (label, probability).

        CLIP is a contrastive model - it is meaningful in comparison, not in
        absolute cosine. Scoring an image against a fixed vocabulary and taking
        the softmax is how it was trained to be used, and it separates product
        categories cleanly where raw cosine does not.
        """
        from PIL import Image

        vocab = list(cfg.get("clip_category_vocabulary") or [])
        path = resolve_asset(image_path)
        if not vocab or not path:
            return None, 0.0
        inp = self.proc(text=vocab, images=[Image.open(path).convert("RGB")],
                        return_tensors="pt", padding=True)
        try:
            with self.torch.no_grad():
                out = self.model(**self._cast(inp))
            probs = out.logits_per_image.float().softmax(-1)[0]
        except (AttributeError, TypeError):
            # Model does not expose contrastive logits (a stub, or a future
            # backbone). Report "no category call" so verify_product falls back
            # to the raw-similarity test and SAYS that is what it did.
            return None, 0.0
        idx = int(probs.argmax())
        return vocab[idx], float(probs[idx])
