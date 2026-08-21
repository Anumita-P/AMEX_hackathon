"""Regression tests for evidence asset path resolution (real vision mode).

Evidence rows / product listings store WEB paths ("/assets/evidence_images/...")
that the API serves from demo_assets/.  Real vision models (CLIP / BLIP-VQA)
must open the FILESYSTEM path instead - the exact bug this guards against was
Image.open("/assets/evidence_images/ev_headphones_listing.jpg") crashing with
FileNotFoundError in AI_MODE=real.
"""
from pathlib import Path

from PIL import Image

from app import config, db


def test_resolver_maps_web_path_to_demo_assets():
    fs = config.asset_fs_path("/assets/evidence_images/ev_headphones_listing.jpg")
    assert fs is not None
    assert fs == config.DEMO_ASSETS_DIR / "evidence_images" / "ev_headphones_listing.jpg"
    assert fs.is_file()


def test_resolver_passthrough_and_missing():
    real = config.DEMO_ASSETS_DIR / "evidence_images" / "ev_laptop_listing.jpg"
    assert config.asset_fs_path(str(real)) == real          # absolute passthrough
    assert config.asset_fs_path("/assets/evidence_images/nope.jpg") is None
    assert config.asset_fs_path(None) is None
    assert config.asset_fs_path("") is None


def test_every_stored_asset_resolves(conn):
    """No stored evidence/document asset or listing image may point at a
    missing file (every referenced asset exists on disk)."""
    paths = [r[0] for r in conn.execute(
        "SELECT asset_path FROM evidence WHERE asset_path IS NOT NULL")]
    paths += [r[0] for r in conn.execute(
        "SELECT listing_image FROM products WHERE listing_image IS NOT NULL")]
    assert paths, "expected demo evidence assets in the DB"
    for p in paths:
        fs = config.asset_fs_path(p)
        assert fs is not None and Path(fs).is_file(), f"unresolvable asset: {p}"


def test_every_vision_image_opens_with_pil(conn):
    """The exact inputs CLIP / BLIP-VQA consume (raster images + product
    listing images) must open with PIL - this is the regression that made
    AI_MODE=real crash with FileNotFoundError on '/assets/...' web paths."""
    paths = [r[0] for r in conn.execute(
        "SELECT asset_path FROM evidence WHERE asset_path IS NOT NULL AND kind='image'")]
    paths += [r[0] for r in conn.execute(
        "SELECT listing_image FROM products WHERE listing_image IS NOT NULL")]
    assert paths, "expected demo vision images in the DB"
    for p in paths:
        fs = config.asset_fs_path(p)
        assert fs is not None, f"unresolvable vision image: {p}"
        with Image.open(fs) as img:          # the exact call CLIP/BLIP make
            img.convert("RGB").size
