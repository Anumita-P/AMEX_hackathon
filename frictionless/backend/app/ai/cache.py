"""Content-addressed cache for hosted-model readings.

Two reasons this is not an optimisation
---------------------------------------

**Quota.** The supplied key is free-tier, and the limit is *20 requests per day
per model*. A single dispute costs a classification, one call per photograph and
one per document; re-running the pipeline after every upload multiplies that. A
demo that re-reads the same QC record four times has spent a fifth of the day's
budget on one file.

**Determinism.** Every hosted call is made at ``temperature=0`` precisely so the
same evidence yields the same reading. If that is true, reading a file twice is
waste; if it is not true, the audit trail is meaningless. Caching makes the
promise enforceable rather than aspirational: a case re-opened tomorrow shows
the reading it was decided on, not a fresh one that might differ.

The key is the SHA-256 of the file bytes plus the exact question asked (item,
prompt version, model, and any record context). Change the file, the question,
or the model, and it is a different entry - so a cache hit is only ever the same
answer to the same question about the same bytes.

Not an answer store for decisions. Only *readings* are cached - what a document
says, what a photograph shows. Scoring and the decision engine re-run every time
on whatever the current evidence is.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from .. import config

CACHE_DIR = config.DATA_DIR / "ai_cache"

# A reading of a file that has not changed does not go stale, but a bounded life
# keeps a demo machine from accumulating forever and lets a prompt fix take
# effect without anyone hunting for a cache to clear.
TTL_SECONDS = int(os.environ.get("AI_CACHE_TTL", str(30 * 24 * 3600)))
ENABLED = os.environ.get("AI_CACHE", "1").lower() in ("1", "true", "yes")


def _key(*parts: object) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(repr(p).encode("utf-8", "replace"))
        h.update(b"\x1f")
    return h.hexdigest()


def file_digest(path: str | Path) -> str:
    """SHA-256 of a file's bytes, or "" if it cannot be read."""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return ""


def key_for(kind: str, digest: str, question: object, model: str) -> str:
    return _key(kind, digest, question, model)


def get(key: str) -> dict | None:
    if not ENABLED or not key:
        return None
    path = CACHE_DIR / f"{key}.json"
    try:
        raw = json.loads(path.read_text("utf-8"))
    except Exception:
        return None
    if time.time() - float(raw.get("stored_at", 0)) > TTL_SECONDS:
        return None
    payload = raw.get("payload")
    return payload if isinstance(payload, dict) else None


def put(key: str, payload: dict) -> None:
    if not ENABLED or not key or not isinstance(payload, dict):
        return
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = CACHE_DIR / f"{key}.json.tmp"
        tmp.write_text(json.dumps({"stored_at": time.time(), "payload": payload}),
                       encoding="utf-8")
        tmp.replace(CACHE_DIR / f"{key}.json")
    except Exception:
        pass                     # a cache that cannot write must not fail a read


def stats() -> dict:
    try:
        files = list(CACHE_DIR.glob("*.json"))
        return {"enabled": ENABLED, "entries": len(files),
                "bytes": sum(f.stat().st_size for f in files),
                "dir": str(CACHE_DIR)}
    except Exception:
        return {"enabled": ENABLED, "entries": 0, "bytes": 0, "dir": str(CACHE_DIR)}
