"""Hybrid retrieval over the rule corpus, with point-in-time filtering.

Why hybrid
----------
Dense embeddings alone are weak on this corpus, because the queries that matter
carry exact tokens a semantic model blurs: ``C08``, ``A01``, ``ISO 4554``,
``4553``, ``s 5.4``, ``30 days``. BM25 nails those and misses paraphrase; the
embedding model does the reverse. Both are run and fused with Reciprocal Rank
Fusion, which needs no score calibration between two incomparable scales.

Why point-in-time
-----------------
A dispute must be judged under the rules in force on its TRANSACTION date, not
on the date someone happens to run the query. Amex republishes the Merchant
Regulations twice a year; citing today's edition against a 2021 transaction
would be wrong in a way nobody would notice. ``as_of`` is therefore a required
habit, not an option: pass the transaction timestamp.

Governance
----------
Only chunks whose source has been promoted to ``status: active`` are returned
by default. Freshly fetched text is ``staging`` and is invisible to the decision
path until a human promotes it.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

RRF_K = 60          # standard Reciprocal Rank Fusion damping


def _tokenize(text: str) -> list[str]:
    # keep alphanumeric code tokens intact: c08, iso4554, 4553, 1026.13
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)*", text.lower())


def _in_force(chunk: dict, as_of: str | None) -> bool:
    if not as_of:
        return True
    start, end = chunk.get("effective_from"), chunk.get("effective_to")
    if start and as_of < start:
        return False
    if end and as_of >= end:
        return False
    return True


class RuleIndex:
    """BM25 + optional dense embeddings over cited rule chunks."""

    def __init__(self, chunks: list[dict], embeddings=None) -> None:
        self.chunks = chunks
        self.embeddings = embeddings          # numpy (n, d), L2-normalised, or None
        from rank_bm25 import BM25Okapi
        self._bm25 = BM25Okapi([_tokenize(c["text"]) for c in chunks])

    # ---------------- persistence ----------------
    @classmethod
    def load(cls, path: str | Path) -> "RuleIndex":
        path = Path(path)
        chunks = json.loads((path / "chunks.json").read_text(encoding="utf-8"))
        emb = None
        vec = path / "embeddings.npy"
        if vec.exists():
            import numpy as np
            emb = np.load(vec)
        return cls(chunks, emb)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "chunks.json").write_text(json.dumps(self.chunks, ensure_ascii=False),
                                          encoding="utf-8")
        if self.embeddings is not None:
            import numpy as np
            np.save(path / "embeddings.npy", self.embeddings)

    # ---------------- search ----------------
    def search(self, query: str, k: int = 5, *, as_of: str | None = None,
               jurisdiction: str | None = None, network: str | None = None,
               kind: str | None = None, include_staging: bool = False,
               query_vector=None) -> list[dict]:
        """Return the top-k cited chunks, most relevant first.

        ``as_of`` should be the transaction timestamp (ISO date), not "now".
        """
        allowed = []
        for i, c in enumerate(self.chunks):
            if not include_staging and c.get("status") != "active":
                continue
            if not _in_force(c, as_of):
                continue
            if jurisdiction and c["jurisdiction"] not in (jurisdiction, "ANY", "INTL"):
                continue
            if network and c.get("network") not in (None, network):
                continue
            if kind and c["kind"] != kind:
                continue
            allowed.append(i)
        if not allowed:
            return []

        # --- lexical ---
        bm = self._bm25.get_scores(_tokenize(query))
        lex_rank = {idx: r for r, idx in enumerate(
            sorted(allowed, key=lambda i: -bm[i]))}

        # --- dense (optional) ---
        rank_sets = [lex_rank]
        if self.embeddings is not None and query_vector is not None:
            import numpy as np
            sims = self.embeddings[allowed] @ np.asarray(query_vector).ravel()
            order = [allowed[j] for j in np.argsort(-sims)]
            rank_sets.append({idx: r for r, idx in enumerate(order)})

        fused: dict[int, float] = {}
        for ranks in rank_sets:
            for idx, r in ranks.items():
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + r + 1)

        ordered = sorted(fused, key=lambda i: -fused[i])

        # De-duplicate: several chunks from one section say the same thing, and
        # five near-identical quotes read as five sources when they are one.
        out, seen = [], set()
        for idx in ordered:
            c = self.chunks[idx]
            key = (c["source_id"], c["section"] or c["page"])
            if key in seen:
                continue
            seen.add(key)
            out.append({**c, "score": round(fused[idx], 5),
                        "bm25": round(float(bm[idx]), 3),
                        "retrieval": "hybrid" if len(rank_sets) > 1 else "bm25"})
            if len(out) >= k:
                break
        return out
