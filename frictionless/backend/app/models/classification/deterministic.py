"""DeterministicClassifier - the offline DEMO classification model.

Why it exists: the demo must run offline on any laptop with zero model
downloads. It is a transparent, auditable lexical-semantic scorer:

  score(type) = 2.2 * exact-keyword hits + 1.0 * category-keyword hits
  confidence  = top / (top + second + 2.0)  -> calibrated to the
                BART-style confidence range our thresholds expect.

It never invents categories: output is always one of the 36 taxonomy codes.
"""
from __future__ import annotations

import re

from ... import config
from .base import ClassificationModel, ClassificationResult

# Broader category-level cues used when no type keyword hits strongly.
CATEGORY_CUES = {
    "FR": ["fraud", "unauthorized", "unauthorised", "not me", "someone else", "stolen card", "hacked"],
    "NR": ["not received", "never received", "not arrived", "no delivery", "package", "parcel", "shipment", "delivered"],
    "QD": ["damaged", "broken", "cracked", "wrong item", "wrong product", "not as described", "defective", "fake", "quality"],
    "BA": ["twice", "duplicate", "double", "wrong amount", "overcharged", "refund", "credit", "incorrect amount", "charged two"],
    "AR": ["authorization", "authorisation", "recurring", "subscription", "trial", "pre-auth"],
    "SP": ["service", "hotel", "booking", "event", "concert", "appointment", "membership"],
}


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


class DeterministicClassifier(ClassificationModel):
    name = "DeterministicClassifier"
    mode = "demo"

    def __init__(self) -> None:
        self.taxonomy = config.taxonomy()
        self.types = self.taxonomy["types"]

    def classify(self, text: str, candidate_codes: list[str] | None = None) -> ClassificationResult:
        text_l = text.lower()
        toks = set(_tokens(text))
        scores: dict[str, float] = {}
        for t in self.types:
            s = 0.0
            for kw in t["keywords"]:
                if kw in text_l:
                    # multi-word keyword: stronger signal
                    s += 2.2 + 0.6 * (len(kw.split()) - 1)
            scores[t["code"]] = s
        # category cues add soft support to every type in the category
        for cat, cues in CATEGORY_CUES.items():
            hits = sum(1 for c in cues if c in text_l)
            if hits:
                for t in self.types:
                    if t["category"] == cat:
                        scores[t["code"]] += 0.8 * hits

        if candidate_codes:
            keep = set(candidate_codes)
            scores = {k: v for k, v in scores.items() if k in keep} or scores

        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        top_code, top_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        if top_score <= 0:
            confidence = 0.20
        else:
            confidence = round(min(0.97, top_score / (top_score + second_score + 2.0) + 0.28), 2)
        label = next(t["label"] for t in self.types if t["code"] == top_code)
        return ClassificationResult(
            type_code=top_code,
            label=label,
            confidence=confidence,
            ranked=[
                {"code": c, "label": next(t["label"] for t in self.types if t["code"] == c),
                 "score": round(s, 2)} for c, s in ranked[:5]
            ],
            model=self.name,
            mode="demo",
            notes=["Deterministic lexical-semantic scoring (DEMO MODE - no neural model ran)."],
        )
