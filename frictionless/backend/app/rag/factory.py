"""Rule-index factory: same safe-fallback idiom as models/vision/factory.py.

If the index has not been built, or nothing in it has been promoted to
``active``, retrieval returns nothing and the caller falls back to the
hand-written KB. The prototype therefore still runs fully offline with no
corpus present, and never silently pretends a citation was retrieved.
"""
from __future__ import annotations

from pathlib import Path

from .. import config

_state: dict | None = None
INDEX_DIR = config.DATA_DIR / "rule_index"


def _build() -> dict:
    global _state
    if _state is not None:
        return _state
    index = None
    error = None
    try:
        from .rule_index import RuleIndex
        if (Path(INDEX_DIR) / "chunks.json").exists():
            index = RuleIndex.load(INDEX_DIR)
    except Exception as exc:                       # pragma: no cover
        error = f"{type(exc).__name__}: {exc}"
    _state = {"index": index, "error": error}
    return _state


def get_rule_index():
    return _build()["index"]


def rag_info() -> dict:
    """Honest report of what the retrieval layer actually has loaded."""
    st = _build()
    idx = st["index"]
    if idx is None:
        return {"available": False, "reason": st["error"] or "no index built",
                "backend": "hand-written rules_kb.yaml (no retrieval)"}
    active = [c for c in idx.chunks if c.get("status") == "active"]
    sources = sorted({c["source_id"] for c in active})
    return {
        "available": bool(active),
        "backend": "hybrid BM25" + (" + dense" if idx.embeddings is not None else ""),
        "chunks_total": len(idx.chunks),
        "chunks_active": len(active),
        "sources_active": sources,
        "publishers": sorted({c["publisher"] for c in active}),
    }


def reset_cache() -> None:
    global _state
    _state = None
