"""spaCy preprocessing layer (Layer 1 support).

spaCy handles sentence segmentation, entity extraction and normalization.
If the spaCy model is not installed, a regex fallback provides the same
interface - the app never depends on downloads at runtime.
"""
from __future__ import annotations

import re

_nlp = None
_backend = "regex-fallback"
try:  # pragma: no cover - depends on environment
    import spacy

    try:
        _nlp = spacy.load("en_core_web_sm")
        _backend = "spaCy en_core_web_sm"
    except Exception:
        _nlp = None
except Exception:
    _nlp = None

AMOUNT_RE = re.compile(r"(?:rs\.?|₹|inr)\s?([\d,]+(?:\.\d+)?)|([\d,]{4,}(?:\.\d+)?)\s?(?:rupees|inr)", re.I)
DATE_RE = re.compile(r"\b(\d{1,2}(?:st|nd|rd|th)?\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{4}|\d{4}-\d{2}-\d{2})\b", re.I)


def backend() -> str:
    return _backend


def preprocess(text: str) -> dict:
    """Return sentences + normalized entities for the classifier."""
    out: dict = {"sentences": [], "amounts_inr": [], "dates": [], "entities": [], "backend": _backend}
    if _nlp is not None:
        doc = _nlp(text)
        out["sentences"] = [s.text.strip() for s in doc.sents]
        out["entities"] = [{"text": e.text, "label": e.label_} for e in doc.ents]
        for e in doc.ents:
            if e.label_ == "MONEY":
                m = re.search(r"[\d,]+(?:\.\d+)?", e.text)
                if m:
                    out["amounts_inr"].append(float(m.group().replace(",", "")))
        # complement spaCy with the regex pass (INR amounts are often tagged
        # CARDINAL rather than MONEY, e.g. "75000 rupees")
        for m in AMOUNT_RE.finditer(text):
            raw = m.group(1) or m.group(2)
            if raw:
                v = float(raw.replace(",", ""))
                if v not in out["amounts_inr"]:
                    out["amounts_inr"].append(v)
    else:
        out["sentences"] = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        for m in AMOUNT_RE.finditer(text):
            raw = m.group(1) or m.group(2)
            if raw:
                out["amounts_inr"].append(float(raw.replace(",", "")))
    for m in DATE_RE.finditer(text):
        out["dates"].append(m.group(1))
    return out
