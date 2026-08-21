#!/usr/bin/env python3
"""Chunk the fetched rule corpus and build the retrieval index.

    python scripts/build_rule_index.py                 # BM25 only (no downloads)
    python scripts/build_rule_index.py --embeddings    # + dense vectors
    python scripts/build_rule_index.py --promote amex-merchant-regs-intl-2026-04

Nothing is retrievable by the decision path until it is promoted to `active`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
CORPUS = ROOT / "corpus" / "rules"
INDEX = ROOT / "data" / "rule_index"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def embed(texts: list[str]):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    dev = ("cuda" if torch.cuda.is_available()
           else "mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(EMBED_MODEL)
    mdl = AutoModel.from_pretrained(EMBED_MODEL).to(dev).eval()
    out = []
    for i in range(0, len(texts), 32):
        batch = tok(texts[i:i + 32], padding=True, truncation=True,
                    max_length=384, return_tensors="pt").to(dev)
        with torch.no_grad():
            h = mdl(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)   # mean pooling
        pooled = torch.nn.functional.normalize(pooled, dim=-1)
        out.append(pooled.cpu().numpy())
        print(f"    embedded {min(i + 32, len(texts))}/{len(texts)}", end="\r")
    print()
    return np.vstack(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", action="store_true")
    ap.add_argument("--promote", nargs="*", default=None,
                    help="source ids to mark active (retrievable by the engine)")
    args = ap.parse_args()

    from app.rag.legal_chunker import chunk_document
    from app.rag.rule_index import RuleIndex

    docs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(CORPUS.glob("*.json"))]
    if not docs:
        print(f"no corpus in {CORPUS} - run scripts/fetch_rules.py first")
        return 1

    promote = set(args.promote or [])
    chunks: list[dict] = []
    for d in docs:
        cs = chunk_document(d)
        status = "active" if d["source_id"] in promote else d.get("status", "staging")
        for c in cs:
            c["status"] = status
        chunks.extend(cs)
        print(f"  {d['source_id']:34} {len(cs):4} chunks   status={status}")

    emb = None
    if args.embeddings:
        print(f"  embedding {len(chunks)} chunks with {EMBED_MODEL} ...")
        emb = embed([c["text"] for c in chunks])

    idx = RuleIndex(chunks, emb)
    idx.save(INDEX)
    active = sum(1 for c in chunks if c["status"] == "active")
    print(f"\n{len(chunks)} chunks -> {INDEX}   ({active} active, "
          f"{len(chunks) - active} staging)")
    if not active:
        print("  NOTE: nothing is active yet. Promote with --promote <source_id>.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
