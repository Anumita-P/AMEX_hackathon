"""Resolve stored evidence asset references to real files on disk.

Evidence rows store `asset_path` as the URL the browser fetches, e.g.

    /assets/evidence_images/ev_laptop_damage.jpg

which `main.py` mounts onto `demo_assets/evidence_images/`. The DEMO adapters
never noticed, because they key off `os.path.basename`. The real CLIP and BLIP
adapters hand the string straight to `PIL.Image.open`, which resolves it as an
absolute filesystem path and fails.

So every real vision adapter goes through `resolve()` first. Keeping this in
one module means Stage A and Stage B cannot disagree about where an image
lives, and a future evidence source only has to be taught here.
"""
from __future__ import annotations

from pathlib import Path

from ... import config

# URL mount point -> directory on disk, mirroring app.mount() in main.py.
_URL_PREFIXES = {
    "/assets/evidence_images/": config.DEMO_ASSETS_DIR / "evidence_images",
    "/assets/evidence_documents/": config.DEMO_ASSETS_DIR / "evidence_documents",
}


def resolve(path: str | Path | None) -> str | None:
    """Map an evidence asset reference onto an existing file, or None.

    Returns None rather than a broken path when nothing exists, so callers can
    fall back deliberately instead of raising deep inside an image decoder.
    """
    if not path:
        return None
    raw = str(path)

    for prefix, directory in _URL_PREFIXES.items():
        if raw.startswith(prefix):
            candidate = directory / raw[len(prefix):]
            return str(candidate) if candidate.exists() else None

    p = Path(raw)
    if p.exists():
        return str(p)

    # Bare "/assets/<something>/<file>" that is not one of the known mounts,
    # or a plain filename: look for the file by name under demo_assets.
    name = p.name
    for directory in _URL_PREFIXES.values():
        candidate = directory / name
        if candidate.exists():
            return str(candidate)

    candidate = config.ROOT / raw.lstrip("/")
    return str(candidate) if candidate.exists() else None


def require(path: str | Path | None) -> str:
    """`resolve` but raising - for call sites that genuinely cannot continue."""
    resolved = resolve(path)
    if resolved is None:
        raise FileNotFoundError(f"evidence asset not found on disk: {path!r}")
    return resolved
