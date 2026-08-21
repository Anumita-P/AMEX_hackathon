"""Adapter-level regression for the AI_MODE=real image-path bug.

Real CLIP ViT-L/14 + BLIP-VQA weights are ~2 GB and cannot be loaded on every
machine (this sandbox has <2 GB RAM), so these tests instantiate the REAL
adapter classes with a tiny fake model/processor and assert the adapters
resolve stored web paths ("/assets/evidence_images/...") to files on disk
BEFORE Image.open - the exact line that used to raise FileNotFoundError:

    FileNotFoundError: '/assets/evidence_images/ev_headphones_listing.jpg'

Full-weight verification remains available via `scripts/real_vision_smoke.py`
on machines with enough memory.
"""
import pytest

from app.models.vision import blip_vqa_model, clip_model

WEB_LISTING = "/assets/evidence_images/ev_headphones_listing.jpg"
WEB_PHOTO = "/assets/evidence_images/ev_headphones_received.jpg"


class _FakeTensors(dict):
    def to(self, device):
        return self


def _fake_clip():
    import torch

    m = clip_model.CLIPVisionModel.__new__(clip_model.CLIPVisionModel)  # skip weight load
    m.torch = torch
    m.device = "cpu"

    class Proc:
        def __call__(self, text=None, images=None, return_tensors=None, padding=False):
            # The adapter must hand us OPENED PIL images, not raw web paths.
            for i in images or []:
                assert hasattr(i, "convert"), f"adapter passed a raw path to the model: {i!r}"
            return _FakeTensors()

    class Model:
        def __call__(self, **inp):
            class Out:
                image_embeds = torch.ones(1, 8)
                text_embeds = torch.ones(1, 8)
            return Out()

    m.proc = Proc()
    m.model = Model()
    return m


def test_clip_adapter_resolves_web_paths():
    clip = _fake_clip()
    ver = clip.verify_product(WEB_PHOTO, WEB_LISTING, "StudioMax ANC headphones")
    assert ver.similarity == pytest.approx(1.0)   # identical embeddings -> cos 1.0
    assert ver.match is True


def test_clip_adapter_raises_clear_error_for_missing_asset():
    clip = _fake_clip()
    with pytest.raises(FileNotFoundError, match="not found on disk"):
        clip.verify_product("/assets/evidence_images/does_not_exist.jpg", None, "x")


def test_blip_adapter_resolves_web_paths():
    m = blip_vqa_model.BLIPVQADamageAssessmentModel.__new__(
        blip_vqa_model.BLIPVQADamageAssessmentModel)  # skip weight load
    m._ask = lambda img, q: {"Is the item damaged?": "yes",
                             "What type of damage is visible on the item?": "cracked screen",
                             "Is the damage severe, moderate, or minor?": "moderate"}.get(q, "yes")
    d = m.assess("/assets/evidence_images/ev_laptop_damage.jpg", "laptop")
    assert d.damaged is True
    assert d.severity == "moderate"
    assert d.mode == "real"


def test_blip_adapter_raises_clear_error_for_missing_asset():
    m = blip_vqa_model.BLIPVQADamageAssessmentModel.__new__(
        blip_vqa_model.BLIPVQADamageAssessmentModel)
    m._ask = lambda img, q: "yes"
    with pytest.raises(FileNotFoundError, match="not found on disk"):
        m.assess("/assets/evidence_images/does_not_exist.jpg", "laptop")
