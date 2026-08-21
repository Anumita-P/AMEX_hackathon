"""Build the local RAG index over the dispute-rule corpus.

Offline-first by design:
  - Embeddings: sentence-transformers/all-MiniLM-L6-v2 (~80 MB, CPU-fast).
  - Vector store: FAISS flat index on disk. No cloud, no API keys.

Corpus sources (all synthetic / demo-labelled, all already in this repo):
  - data/rules_corpus/*.json        supplementary procedural + evidentiary rules
  - configuration/rules_kb.yaml     the substantive governing rules the
                                    reasoning engine already cites deterministically
  - configuration/evidence_rules.yaml   per-type evidence requirements
  - configuration/taxonomy.yaml     internal type <-> label mappings

Folding the existing YAML config in matters: it means retrieval can only ever
surface rules this system already ships, and the deterministic citation chosen
by `reasoning.rule_citation()` is guaranteed to exist in the index too.

Usage:
    python backend/app/rag/build_rule_index.py

Outputs:
    backend/app/rag/index/rules.faiss
    backend/app/rag/index/rules_meta.json
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CORPUS_DIR = ROOT / "data" / "rules_corpus"
CONFIG_DIR = ROOT / "configuration"
INDEX_DIR = Path(__file__).parent / "index"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _doc(rule_id, network, categories, title, text, kind, embed_text=None):
    return {
        "rule_id": rule_id,
        "network": (network or "any").upper(),
        "categories": categories or ["*"],
        "title": title,
        "text": " ".join(str(text).split()),
        "kind": kind,
        "embed_text": embed_text or f"{title}. {text}",
    }


def load_corpus_rules() -> list[dict]:
    """data/rules_corpus/*.json - the supplementary rule corpus."""
    docs = []
    for f in sorted(CORPUS_DIR.glob("*.json")):
        for rule in json.loads(f.read_text(encoding="utf-8")):
            cats = rule.get("categories", ["*"])
            docs.append(_doc(
                rule["rule_id"], rule.get("network", "any"), cats,
                rule["title"], rule["text"], "network_rule",
                embed_text=(f"{rule['title']}. Applies to {', '.join(cats)} on "
                            f"{rule.get('network', 'any')}. {rule['text']}"),
            ))
    return docs


def load_rules_kb() -> list[dict]:
    """configuration/rules_kb.yaml - the rules reasoning.py already cites."""
    import yaml

    f = CONFIG_DIR / "rules_kb.yaml"
    if not f.exists():
        return []
    kb = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
    docs = []
    for r in kb.get("rules", []):
        docs.append(_doc(r["id"], r.get("network", "ALL"), ["*"],
                         r["title"], r["text"], "rules_kb"))
    return docs


def load_evidence_requirements() -> list[dict]:
    """configuration/evidence_rules.yaml - what each dispute type must show."""
    import yaml

    f = CONFIG_DIR / "evidence_rules.yaml"
    if not f.exists():
        return []
    cfg = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
    labels = _taxonomy_labels()
    docs = []
    for type_code, items in (cfg.get("rules") or {}).items():
        req = []
        for it in items:
            mark = "required" if it.get("critical") else "supporting"
            req.append(f"{it['item'].replace('_', ' ')} ({mark}, supplied by "
                       f"{it.get('source', 'either party')})")
        if not req:
            continue
        label = labels.get(type_code, type_code)
        text = (f"Evidence requirements for {type_code} ({label}): " + "; ".join(req)
                + ". Items marked required must be present for the case to auto-resolve "
                  "in favour of the party they support. [SYNTHETIC DEMO CONFIGURATION]")
        docs.append(_doc(f"EVREQ-{type_code}", "ALL", [type_code],
                         f"Evidence requirements - {type_code} {label}", text,
                         "evidence_requirement"))
    return docs


def _taxonomy_labels() -> dict:
    import yaml

    f = CONFIG_DIR / "taxonomy.yaml"
    if not f.exists():
        return {}
    tax = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
    return {t["code"]: t["label"] for t in tax.get("types", [])}


def load_taxonomy_documents() -> list[dict]:
    """configuration/taxonomy.yaml - so type mappings are citable too."""
    import yaml

    f = CONFIG_DIR / "taxonomy.yaml"
    if not f.exists():
        return []
    tax = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
    cats = tax.get("categories", {})
    docs = []
    for t in tax.get("types", []):
        kw = ", ".join(t.get("keywords", []))
        text = (f"Internal dispute type {t['code']} is '{t['label']}', in category "
                f"{t['category']} ({cats.get(t['category'], t['category'])}). "
                f"Indicative claim language: {kw}. [SYNTHETIC DEMO TAXONOMY]")
        docs.append(_doc(f"TAX-{t['code']}", "ALL", [t["code"]],
                         f"Taxonomy - {t['code']} {t['label']}", text, "taxonomy"))
    return docs


def build_documents() -> list[dict]:
    return (load_corpus_rules() + load_rules_kb()
            + load_evidence_requirements() + load_taxonomy_documents())


def main() -> None:
    import numpy as np
    from sentence_transformers import SentenceTransformer
    import faiss

    docs = build_documents()
    if not docs:
        raise SystemExit("No corpus documents found - check data/rules_corpus/ and configuration/")

    kinds: dict[str, int] = {}
    for d in docs:
        kinds[d["kind"]] = kinds.get(d["kind"], 0) + 1
    print(f"[rag] {len(docs)} documents in corpus: {kinds}")

    model = SentenceTransformer(EMBED_MODEL)
    emb = model.encode([d["embed_text"] for d in docs],
                       normalize_embeddings=True, show_progress_bar=True)
    emb = np.asarray(emb, dtype="float32")

    index = faiss.IndexFlatIP(emb.shape[1])   # cosine, vectors are normalised
    index.add(emb)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_DIR / "rules.faiss"))
    meta = [{k: d[k] for k in ("rule_id", "network", "categories", "title", "text", "kind")}
            for d in docs]
    (INDEX_DIR / "rules_meta.json").write_text(json.dumps(meta, indent=2))
    (INDEX_DIR / "index_meta.json").write_text(json.dumps({
        "embed_model": EMBED_MODEL,
        "dimension": int(emb.shape[1]),
        "n_documents": len(docs),
        "kinds": kinds,
        "offline": True,
    }, indent=2))
    print(f"[rag] index written -> {INDEX_DIR}")


if __name__ == "__main__":
    main()
