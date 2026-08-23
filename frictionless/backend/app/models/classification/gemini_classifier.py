"""Dispute classification by a language model, over the configured taxonomy.

Why, when a zero-shot classifier is already loaded
--------------------------------------------------
Zero-shot entailment scores a complaint against each label independently and
picks the highest. It has no way to reason about the difference between two
labels that are lexically close and legally distinct. The primary demo case is
exactly that failure:

    "when I opened the box the laptop screen was cracked. There are visible
     fracture lines across the display."

`deberta-v3-large-zeroshot-v2.0` returns **QD-04 "Defective / does not work"**
at 0.548 confidence. The correct answer is **QD-01 "Damaged goods received"**.
Both are about a product that is not right, both are in the QD category, and
"cracked screen" entails "does not work" about as strongly as it entails
"damaged" if you are scoring each label on its own. The distinction that
matters - *arrived broken* versus *stopped working* - is a discrimination
between two candidates, which is precisely what independent scoring cannot do.

So the model is shown the whole taxonomy at once and asked to choose, with the
distinguishing question stated. Nothing about the taxonomy is written here: the
labels, codes and keywords all come from ``configuration/taxonomy.yaml``, so
adding a dispute type needs no change to this file.

Confidence
----------
The model reports its own confidence and it is used as-is, gated by the same
``classification_gates`` machinery as every other backend. That gate is what
routes an uncertain classification to a human, so a model that says 0.55 must
be believed when it says 0.55.

Failure is honest: any error raises, and the factory falls back to the local
zero-shot classifier, which reports itself as the backend that ran.
"""
from __future__ import annotations

from ... import config
from ...ai import cache, gemini
from .base import ClassificationModel, ClassificationResult

SYSTEM = (
    "You classify payment-card disputes into an issuer's internal taxonomy. "
    "You choose from the supplied list only. You never invent a code. You "
    "report the confidence you actually have: a complaint that genuinely fits "
    "two types should not be reported at 0.95."
)


def _schema(codes: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "type_code": {"type": "string", "enum": codes},
            "confidence": {"type": "number"},
            "reason": {"type": "string",
                       "description": "One sentence: the phrase in the complaint that decided it."},
            "runner_up": {"type": "string", "enum": codes},
            "runner_up_confidence": {"type": "number"},
        },
        "required": ["type_code", "confidence", "reason"],
    }


class GeminiClassifier(ClassificationModel):
    name = "gemini (taxonomy choice)"
    mode = "real"

    def __init__(self) -> None:
        if not gemini.available():
            raise RuntimeError("GEMINI_API_KEY is not set")
        self.types = config.taxonomy()["types"]
        self.by_code = {t["code"]: t for t in self.types}
        self.checkpoint = gemini.model_name("classification")
        self.name = f"{self.checkpoint} (taxonomy choice)"

    def _catalogue(self, candidate_codes: list[str] | None) -> list[dict]:
        if not candidate_codes:
            return self.types
        keep = [self.by_code[c] for c in candidate_codes if c in self.by_code]
        return keep or self.types

    def classify(self, text: str,
                 candidate_codes: list[str] | None = None) -> ClassificationResult:
        types = self._catalogue(candidate_codes)
        lines = []
        for t in types:
            kw = ", ".join((t.get("keywords") or [])[:6])
            lines.append(f"  {t['code']}  {t['label']}" + (f"   (e.g. {kw})" if kw else ""))
        catalogue = "\n".join(lines)

        prompt = (
            "Classify this card member's complaint into exactly one internal "
            "dispute type.\n\n"
            f"COMPLAINT:\n“{(text or '').strip()[:4000]}”\n\n"
            f"TYPES:\n{catalogue}\n\n"
            "Choose by what actually happened, not by which words appear. Some "
            "types are close neighbours and the difference is the mechanism:\n"
            "  - goods that ARRIVED damaged or broken are 'damaged goods "
            "received'; goods that arrived intact and later stopped working, or "
            "never functioned despite being undamaged, are 'defective / does "
            "not work'. A cracked screen found on opening the box is damage.\n"
            "  - goods that never arrived are non-receipt, not damage.\n"
            "  - a charge the card member did not make is fraud; a charge they "
            "made and now disputes the amount of is billing.\n"
            "  - within cancellation/return disputes the neighbours are close, "
            "and the distinguishing fact is stated plainly:\n"
            "      * goods RECEIVED and then sent back = goods returned; goods "
            "REFUSED at the door and never accepted = delivery refused. Both "
            "end with no credit, but only one was ever in the customer's hands.\n"
            "      * a ONE-OFF order cancelled before fulfilment = order "
            "cancelled; an ONGOING subscription or membership cancelled and "
            "still billing = recurring charge after cancellation. If the "
            "customer describes repeated or monthly charges, it is recurring.\n"
            "      * a trial that ended and converted to a paid plan is the "
            "free-trial type, not the general recurring one.\n\n"
            "Give the confidence you actually have, and name the runner-up when "
            "two types genuinely compete."
        )
        codes = [t["code"] for t in types]
        ck = cache.key_for("classify", "", prompt, self.checkpoint)
        data = cache.get(ck)
        if data is None:
            out = gemini.generate(prompt, schema=_schema(codes), system=SYSTEM,
                                  stage="classification")
            if not out.ok:
                raise RuntimeError(f"gemini classification failed: {out.error}")
            data = out.data
            cache.put(ck, data)

        code = (data.get("type_code") or "").strip()
        if code not in self.by_code:
            raise RuntimeError(f"model returned an unknown type code: {code!r}")
        entry = self.by_code[code]
        confidence = max(0.0, min(1.0, float(data.get("confidence") or 0.0)))

        ranked = [{"code": code, "label": entry["label"], "score": round(confidence, 4)}]
        runner = (data.get("runner_up") or "").strip()
        if runner in self.by_code and runner != code:
            ranked.append({
                "code": runner, "label": self.by_code[runner]["label"],
                "score": round(max(0.0, min(1.0, float(
                    data.get("runner_up_confidence") or 0.0))), 4)})

        notes = []
        if data.get("reason"):
            notes.append(str(data["reason"])[:300])
        return ClassificationResult(
            type_code=code, label=entry["label"], confidence=round(confidence, 4),
            ranked=ranked, model=self.name, mode="real", notes=notes)
