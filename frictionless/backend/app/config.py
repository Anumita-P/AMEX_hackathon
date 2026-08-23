"""Application configuration.

Everything that can change between environments lives here or in
configuration/*.yaml. AI_MODE controls whether real ML models run:

    AI_MODE=auto  (default) -> use real models if installed, else DEMO fallback
    AI_MODE=real            -> require real models; still falls back safely
    AI_MODE=demo            -> deterministic precomputed inference (offline)

The system is OFFLINE-FIRST: no external API is ever required.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configuration"
DATA_DIR = ROOT / "data"
DEMO_ASSETS_DIR = ROOT / "demo_assets"
VALIDATION_DIR = ROOT / "validation"
# Private store for encrypted-at-rest uploads. NOT served statically.
SECURE_EVIDENCE_DIR = DATA_DIR / "secure_evidence"


def asset_fs_path(asset_path: str | None) -> Path | None:
    """Resolve a stored evidence-asset reference to a real filesystem path.

    Evidence rows and product listings store *web* paths such as
    ``/assets/evidence_images/ev_laptop_listing.jpg`` — the API serves those
    URLs from ``DEMO_ASSETS_DIR`` (see ``main.py`` mounts).  Real vision models
    (CLIP / BLIP-VQA) need the filesystem path instead; passing the raw web
    path to ``Image.open`` crashes with FileNotFoundError.  This resolver is
    the single place that maps between the two, so it works on any clone
    (paths are repo-relative, never hard-coded) and accepts:

      * an already-absolute/relative path that exists on disk (passthrough),
      * a ``/assets/...`` web path (mapped under ``DEMO_ASSETS_DIR``).

    Returns ``None`` when the asset cannot be resolved.
    """
    if not asset_path:
        return None
    direct = Path(asset_path)
    if direct.is_file():
        return direct
    if asset_path.startswith("/assets/"):
        candidate = DEMO_ASSETS_DIR / asset_path[len("/assets/"):].lstrip("/")
        if candidate.is_file():
            return candidate
    return None


def _load_dotenv() -> None:
    """Minimal dependency-free .env loader.

    Real environment variables always win (``setdefault``), so a deployed
    secret is never overridden by a file. Only simple ``KEY=VALUE`` lines are
    supported; that is all the MVP needs.
    """
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()

DB_PATH = Path(os.environ.get("DISPUTE_DB", DATA_DIR / "amex_disputes.db"))

# auto   use the real models if their dependencies are installed, else DEMO
# real    prefer real models, but fall back to DEMO stand-ins if one is missing
# demo    deterministic offline path, chosen deliberately
# strict  every model must genuinely load or the app REFUSES TO START.
#         `real` degrades silently, which is right on a laptop and wrong for a
#         demonstration or a deployment: the system keeps serving while quietly
#         answering with something weaker. Use strict whenever anyone is
#         watching, or anything depends on the answer.
AI_MODE = os.environ.get("AI_MODE", "auto").lower()   # auto | real | demo | strict
# Stage pacing for the live pipeline (seconds). Set PIPELINE_FAST=1 in tests.
FAST = os.environ.get("PIPELINE_FAST", "0") == "1"
STAGE_DELAY = 0.0 if FAST else float(os.environ.get("STAGE_DELAY", "0.85"))

PRODUCT_NAME = "Frictionless"
PRODUCT_TAGLINE = "Evidence-first dispute & chargeback resolution"


def _load(name: str) -> dict:
    with open(CONFIG_DIR / name, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


_taxonomy = _network_mapping = _evidence_rules = _decision = _rules_kb = None


def taxonomy() -> dict:
    global _taxonomy
    if _taxonomy is None:
        _taxonomy = _load("taxonomy.yaml")
    return _taxonomy


def network_mapping() -> dict:
    global _network_mapping
    if _network_mapping is None:
        _network_mapping = _load("network_mapping.yaml")
    return _network_mapping


def evidence_rules() -> dict:
    global _evidence_rules
    if _evidence_rules is None:
        _evidence_rules = _load("evidence_rules.yaml")
    return _evidence_rules


def reload_evidence_rules() -> dict:
    """Drop the cached matrix so a promotion takes effect without a restart.

    The analyst review screen writes evidence_rules.yaml at runtime; without
    this the process would keep serving the copy it read at boot and the
    reviewer would see their own change ignored.
    """
    global _evidence_rules
    _evidence_rules = None
    return evidence_rules()


def decision_config() -> dict:
    global _decision
    if _decision is None:
        _decision = _load("decision.yaml")
    return _decision


def rules_kb() -> dict:
    global _rules_kb
    if _rules_kb is None:
        _rules_kb = _load("rules_kb.yaml")
    return _rules_kb
