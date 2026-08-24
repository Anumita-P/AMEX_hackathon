"""Two-stage image understanding with a vision-language model.

Why this stage exists alongside CLIP
------------------------------------
The handover recorded a measured finding: **CLIP cannot establish product
identity.** A *different* headphone model scored 0.713 against its listing while
the *genuine* laptop scored 0.693 - no threshold separates them, because CLIP
encodes category, not instance. The conclusion at the time was to take identity
from the SKU record instead, which is exact and auditable but only works when
the purchase HAS a SKU record. A dispute filed against a shop typed in free-text
has no listing image and no SKU, and that is precisely the case where the photo
is the only thing anyone can look at.

A vision-language model can do what CLIP structurally cannot: *read* the brand
and model off the device, and say what it sees. "Samsung Galaxy A22" printed on
a box, or the shape of a laptop lid, is a legible fact about the image rather
than a distance in an embedding space.

So the stages are what they were, answered by a model that can answer them:

    Stage A   identity   is this the product that was purchased?
    Stage B   damage     is it damaged, how badly, and is that consistent
                         with what the customer described?

What is deliberately preserved
------------------------------
* **The trained CLIP head still runs.** It is calibrated on 9,959 labelled
  images and reports measured frequencies; this model reports a judgement.
  Where they disagree the disagreement is recorded rather than resolved, and a
  case whose two independent readers disagree is exactly the sort that should
  reach a human.
* **Nothing here decides.** Identity and damage are inputs to scoring, which is
  unchanged, local and auditable.
* **Failure is honest.** No key, no network, or a refusal returns ok=False and
  the caller keeps the CLIP result and labels the stage accordingly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ...ai import cache, gemini

SEVERITIES = ("none", "minor", "moderate", "severe")

SYSTEM = (
    "You are a claims examiner looking at photographic evidence in a payment "
    "dispute. You describe only what is visible. You never assume damage that "
    "you cannot see, and you never excuse damage that you can. If the image is "
    "too dark, blurred or cropped to judge, say so instead of guessing."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "shows_product": {
            "type": "boolean",
            "description": ("Does the photograph show a product/item at all, as "
                            "opposed to a document, screenshot, receipt, person "
                            "or scene?"),
        },
        "visible_product": {
            "type": "string",
            "description": ("What the item appears to be, as specifically as the "
                            "image allows, e.g. 'black Samsung smartphone', "
                            "'silver 14-inch laptop'."),
        },
        "read_brand": {"type": "string",
                       "description": "Brand text legible ON the item or its packaging, else null."},
        "read_model": {"type": "string",
                       "description": "Model name/number legible on the item or packaging, else null."},
        "identity_match": {
            "type": "string",
            "enum": ["match", "mismatch", "cannot_tell"],
            "description": ("Whether the item shown is the product that was "
                            "purchased. 'cannot_tell' when the category fits but "
                            "nothing identifies the specific model - that is the "
                            "honest answer for most photographs."),
        },
        "identity_reason": {"type": "string",
                            "description": "One sentence on what decided that."},
        "usable_as_condition_evidence": {
            "type": "boolean",
            "description": ("Can the item's physical condition be judged from "
                            "this image? False for a barcode label, a catalogue "
                            "render, a sealed carton, or an unreadably poor photo."),
        },
        "damaged": {
            "type": "string",
            "enum": ["yes", "no", "cannot_tell"],
            "description": "Is there visible damage to the item itself?",
        },
        "severity": {
            "type": "string",
            "enum": ["none", "minor", "moderate", "severe", "unknown"],
        },
        "damage_types": {"type": "array", "items": {"type": "string"},
                         "description": "e.g. cracked screen, dent, scratch, tear, water damage."},
        "damage_description": {"type": "string",
                               "description": "What is visibly wrong, in one or two sentences."},
        "consistent_with_claim": {
            "type": "string",
            "enum": ["consistent", "inconsistent", "cannot_tell"],
            "description": "Does what you see match what the customer said happened?",
        },
        "consistency_reason": {"type": "string"},
        "confidence": {"type": "number", "description": "0-1 in your reading of this image."},
    },
    "required": ["shows_product", "identity_match", "usable_as_condition_evidence",
                 "damaged", "severity", "confidence"],
}


@dataclass
class VisionReading:
    ok: bool
    shows_product: bool = False
    visible_product: str = ""
    read_brand: str = ""
    read_model: str = ""
    identity_match: str = "cannot_tell"
    identity_reason: str = ""
    usable: bool = True
    damaged: str = "cannot_tell"
    severity: str = "unknown"
    damage_types: list = field(default_factory=list)
    damage_description: str = ""
    consistent_with_claim: str = "cannot_tell"
    consistency_reason: str = ""
    confidence: float = 0.0
    model: str = ""
    latency_ms: int = 0
    error: str = ""
    cached: bool = False

    @property
    def damaged_bool(self) -> bool | None:
        """Tri-state, because 'cannot tell' must not collapse into 'no'.

        A False here would be read downstream as "the model looked and found
        nothing wrong", which is a different claim from "the model could not
        tell", and only one of them should count against the card member.
        """
        return {"yes": True, "no": False}.get(self.damaged)


def available() -> bool:
    return gemini.available()


def _prompt(product_text: str, product_type: str, claim: str | None) -> str:
    lines = [
        "Examine this photograph, submitted as evidence in a payment dispute.",
        "",
        "Stage A - identity. Say what the item is. Read any brand or model text "
        "visible on the item or its packaging. Then say whether it is the "
        "product that was purchased.",
    ]
    if product_text:
        lines.append(f"    The purchase record says: {product_text}")
    if product_type:
        lines.append(f"    Expected category: {product_type}")
    lines += [
        "",
        "    Answer 'cannot_tell' unless something actually identifies the "
        "specific model. Most photographs show a category, not an instance, and "
        "guessing 'match' from a plausible shape is how the wrong item gets "
        "accepted as the right one.",
        "",
        "Stage B - condition. First, can this image support a judgement about "
        "the item's condition at all? A printed label, a catalogue render or a "
        "sealed box cannot, however sharp it is. If it can, say whether there "
        "is visible damage, how severe, and what kind.",
    ]
    if claim:
        lines += ["",
                  "Finally, compare what you see with what the customer says "
                  f"happened:\n    “{claim.strip()[:600]}”"]
    return "\n".join(lines)


def analyse(image_path: str | Path, product_text: str = "",
            product_type: str = "", claim: str | None = None) -> VisionReading:
    """Read one photograph. Never raises; ok=False means keep the CLIP result."""
    p = Path(image_path)
    if not p.is_file():
        return VisionReading(False, error=f"file not found: {p}")
    if not gemini.available():
        return VisionReading(False, error="GEMINI_API_KEY is not set")

    prompt = _prompt(product_text, product_type, claim)
    model = gemini.model_name("vision")
    ck = cache.key_for("vision", cache.file_digest(p), prompt, model)
    hit = cache.get(ck)
    if hit is not None:
        return _from_payload(hit, model, cached=True)

    out = gemini.generate(prompt, files=[p], schema=SCHEMA, system=SYSTEM,
                          stage="vision")
    if not out.ok:
        return VisionReading(False, error=out.error, model=out.model,
                             latency_ms=out.latency_ms)
    cache.put(ck, out.data)
    return _from_payload(out.data, out.model, latency_ms=out.latency_ms)


def _from_payload(d: dict, model: str, *, cached: bool = False,
                  latency_ms: int = 0) -> VisionReading:
    severity = (d.get("severity") or "unknown").lower()
    if severity not in SEVERITIES:
        severity = "unknown"
    return VisionReading(
        ok=True,
        shows_product=bool(d.get("shows_product")),
        visible_product=(d.get("visible_product") or "").strip(),
        read_brand=(d.get("read_brand") or "").strip(),
        read_model=(d.get("read_model") or "").strip(),
        identity_match=(d.get("identity_match") or "cannot_tell").lower(),
        identity_reason=(d.get("identity_reason") or "").strip(),
        usable=bool(d.get("usable_as_condition_evidence", True)),
        damaged=(d.get("damaged") or "cannot_tell").lower(),
        severity=severity,
        damage_types=list(d.get("damage_types") or []),
        damage_description=(d.get("damage_description") or "").strip(),
        consistent_with_claim=(d.get("consistent_with_claim") or "cannot_tell").lower(),
        consistency_reason=(d.get("consistency_reason") or "").strip(),
        confidence=float(d.get("confidence") or 0.0),
        model=model, latency_ms=latency_ms, cached=cached,
    )
