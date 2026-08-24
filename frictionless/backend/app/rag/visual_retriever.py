"""Visual evidence retrieval over the damage reference library.

Role in the system — read this before changing anything
-------------------------------------------------------
This retriever is **advisory context, not a decision input**. Severity continues
to come from CLIP zero-shot classification in
``models/vision/clip_damage_model.py``; nothing here touches the score, the
band, or the refund. What it adds is *provenance that can be inspected*: the five
labelled reference images this photo most resembles, shown next to the evidence
so a human can check the machine's reasoning in a glance rather than trusting a
number.

Why it does not drive severity
------------------------------
Measured on the demo evidence (7 photos), k-NN over this corpus was right about
3 times. The failure is structural, not a tuning problem: **every one of the 12
categories is a problem category** - damaged, broken, missing, wrong, spilled.
There is no "intact product" class, so an undamaged retail box has nowhere
correct to land and returns a confident-looking 0.784 against `missing_parts`.
A one-sided corpus can identify damage; it cannot recognise the absence of it,
and a refund engine that invents damage on good evidence is worse than one with
no library at all.

What it is genuinely good at is positive identification. The cracked laptop
screen retrieves `damaged_phone_screen` at 0.859 with an unanimous top-3 - the
correct damage type, from labels a human assigned, not from the model being
asked to grade itself.

The confidence floor
--------------------
``ACCEPT_FLOOR`` and top-k agreement mark a retrieval "confident". On the demo
set that fires only for the cracked screen, which is the intended behaviour:
speak up when sure, stay quiet otherwise. It is a rule chosen from 7
observations, not a calibrated threshold, and it is labelled as such wherever it
surfaces.
"""
from __future__ import annotations

import json
from pathlib import Path

from .. import config

CORPUS_DIR = config.ROOT / "corpus" / "damage_reference"
ACCEPT_FLOOR = 0.80          # top-1 cosine required before a verdict is "confident"
AGREEMENT_K = 3              # how many neighbours must share a category

_state: dict | None = None


def _load() -> dict:
    global _state
    if _state is not None:
        return _state
    manifest = CORPUS_DIR / "manifest.jsonl"
    vectors = CORPUS_DIR / "embeddings.npy"
    ids_file = CORPUS_DIR / "index_ids.json"
    if not (manifest.exists() and vectors.exists() and ids_file.exists()):
        _state = {"available": False, "reason": "reference library not built"}
        return _state
    try:
        import numpy as np
        rows = {r["id"]: r for r in map(json.loads, manifest.read_text().splitlines()) if r}
        _state = {
            "available": True,
            "rows": rows,
            "ids": json.loads(ids_file.read_text()),
            "vectors": np.load(vectors),
        }
    except Exception as exc:                                   # pragma: no cover
        _state = {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
    return _state


def reset_cache() -> None:
    global _state
    _state = None


def info() -> dict:
    """Honest report of the library actually loaded."""
    st = _load()
    if not st["available"]:
        return {"available": False, "reason": st.get("reason")}
    from collections import Counter
    cats = Counter(st["rows"][i]["category"] for i in st["ids"])
    return {
        "available": True,
        "indexed": len(st["ids"]),
        "total_in_manifest": len(st["rows"]),
        "categories": dict(sorted(cats.items())),
        "provenance": next(iter(st["rows"].values()))["provenance"],
        "license": next(iter(st["rows"].values()))["license"],
        "all_synthetic": True,
        "has_intact_class": False,
        "role": "advisory context only - does not influence severity or the score",
    }


def neighbours(image_embedding, k: int = 5) -> dict:
    """Nearest labelled reference images for an already-embedded photo.

    ``image_embedding`` must be an L2-normalised CLIP image vector, produced by
    the same encoder used to build the index.
    """
    st = _load()
    if not st["available"]:
        return {"available": False, "reason": st.get("reason"), "neighbours": []}

    import numpy as np
    sims = st["vectors"] @ np.asarray(image_embedding, dtype=np.float32).ravel()
    order = np.argsort(-sims)[:k]

    out = []
    for j in order:
        row = st["rows"][st["ids"][j]]
        out.append({
            "id": row["id"],
            "category": row["category"],
            "internal_type": row["internal_type"],
            "severity_prior": row["severity_prior"],
            "similarity": round(float(sims[j]), 3),
            "thumbnail": f"/reference/{Path(row['file']).name}",
            "label_origin": row["label_origin"],
        })

    top = out[0] if out else None
    agree = sum(1 for n in out[:AGREEMENT_K] if top and n["category"] == top["category"])
    confident = bool(top and top["similarity"] >= ACCEPT_FLOOR and agree == AGREEMENT_K)

    return {
        "available": True,
        "neighbours": out,
        "top_category": top["category"] if top else None,
        "top_similarity": top["similarity"] if top else None,
        "agreement": f"{agree}/{AGREEMENT_K}",
        "confident": confident,
        "floor": ACCEPT_FLOOR,
        "influences_decision": False,
        "note": (
            "Advisory context. Severity comes from CLIP zero-shot classification, "
            "not from these neighbours. The reference library contains only "
            "problem categories - there is no 'intact product' class - so it can "
            "identify a damage type but cannot recognise undamaged goods."
        ),
    }
