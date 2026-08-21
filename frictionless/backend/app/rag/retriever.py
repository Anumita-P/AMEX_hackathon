"""RuleRetriever - the retrieval half of the Layer 7 RAG mechanism.

Given the structured decision facts (internal type, network, factor notes),
returns the top-k governing rules WITH rule_id citations. The retriever never
generates text; it only fetches. Generation stays constrained - see
`reasoning_integration.py`.

Retrieval is hybrid, and the order is the point:

  1. Hard filter  : network match + type/category eligibility. This is
                    CONFIGURATION, not ML. An embedding is never permitted to
                    decide that a rule governs a case; it may only rank rules
                    that the config already says are eligible.
  2. Dense rerank : FAISS cosine similarity over MiniLM embeddings.

Availability is optional by design. If faiss / sentence-transformers are not
installed, or the index has not been built, `RuleRetriever.available()` is
False and the reasoning engine falls back to its deterministic citation with
no loss of correctness - the explanation simply carries fewer supporting
references. Nothing in the decision path depends on retrieval.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

INDEX_DIR = Path(__file__).parent / "index"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_singleton: "RuleRetriever | None" = None
_lock = threading.Lock()


class RuleRetriever:
    """Loads the FAISS index once; `ready` reports whether it actually loaded."""

    def __init__(self) -> None:
        self.ready = False
        self.reason = ""
        self.meta: list[dict] = []
        self.index = None
        self.model = None
        self._encode_lock = threading.Lock()

        faiss_path = INDEX_DIR / "rules.faiss"
        meta_path = INDEX_DIR / "rules_meta.json"
        if not faiss_path.exists() or not meta_path.exists():
            self.reason = ("rule index not built - run "
                           "`python backend/app/rag/build_rule_index.py`")
            return
        try:
            import faiss
            from sentence_transformers import SentenceTransformer

            self.index = faiss.read_index(str(faiss_path))
            self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.model = SentenceTransformer(EMBED_MODEL)
            self.ready = True
        except Exception as exc:
            self.reason = f"retrieval dependencies unavailable ({type(exc).__name__}: {exc})"

    # ------------------------------------------------------------------ #
    def _eligible(self, doc: dict, type_code: str, category: str, network: str) -> bool:
        """Hard config filter. Never an embedding decision.

        Scope matching is deliberately strict. A document scoped to a specific
        internal type (`QD-06`) matches ONLY that type - it must not match its
        siblings just because they share a category prefix, or a damaged-goods
        case ends up citing "QD-06 Counterfeit product received". A document
        scoped to a bare category (`QD`) matches every type in it, and `*`
        matches everything.
        """
        net = (doc.get("network") or "ANY").upper()
        net_ok = net in ("ANY", "ALL", (network or "").upper())
        cats = doc.get("categories") or ["*"]
        cat_ok = "*" in cats or type_code in cats or (bool(category) and category in cats)
        return net_ok and cat_ok

    def retrieve(self, type_code: str, category: str, network: str,
                 query_facts: list, k: int = 3) -> list[dict]:
        """Top-k eligible rules ranked by similarity to the structured facts."""
        if not self.ready:
            return []
        import numpy as np

        query = (f"Dispute type {type_code} ({category}) on {network} network. "
                 + " ".join(str(f) for f in query_facts if f))
        with self._encode_lock:                       # SentenceTransformer isn't thread-safe
            q = self.model.encode([query], normalize_embeddings=True)
        q = np.asarray(q, dtype="float32")

        # Over-fetch, then apply the hard config filter to what came back.
        want = min(max(k * 10, 40), self.index.ntotal)
        scores, idxs = self.index.search(q, want)

        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            doc = self.meta[idx]
            if not self._eligible(doc, type_code, category, network):
                continue
            results.append({
                "rule_id": doc["rule_id"],
                "title": doc["title"],
                "text": doc["text"],
                "kind": doc.get("kind", "rule"),
                "similarity": round(float(score), 3),
            })
            if len(results) >= k:
                break
        return results

    def info(self) -> dict:
        return {
            "available": self.ready,
            "reason": self.reason or None,
            "n_documents": len(self.meta),
            "embed_model": EMBED_MODEL if self.ready else None,
            "index_dir": str(INDEX_DIR),
            "offline": True,
        }


def get_retriever() -> RuleRetriever:
    """Lazy process-wide singleton so the index and encoder load exactly once."""
    global _singleton
    if _singleton is None:
        with _lock:
            if _singleton is None:
                _singleton = RuleRetriever()
    return _singleton


def available() -> bool:
    return get_retriever().ready


def reset_cache() -> None:
    """Drop the cached retriever (used by tests after rebuilding the index)."""
    global _singleton
    with _lock:
        _singleton = None
