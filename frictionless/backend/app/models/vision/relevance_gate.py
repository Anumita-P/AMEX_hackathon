"""Stage A2 — is this photograph usable evidence at all?

Runs BEFORE any damage assessment, and answers a question every damage model
gets wrong when asked it implicitly: *is this even a photograph of the product's
condition?*

Why it has to exist
-------------------
Measured on the demo evidence, both damage models fail identically on the same
two images, and for the same reason - neither has anywhere to put a photo that
is not about condition:

    printed SKU label      calibrated head -> p(damaged) 0.713   (it is a label)
    parcel on a doorstep   calibrated head -> p(damaged) 0.636   (nothing is damaged)

A severity model asked "how damaged is this?" must answer *something*. Asked
about a barcode, it invents damage - and that number then multiplies into a
refund. The gate removes the question rather than trying to tune the answer.

It also catches the merchant's catalogue render, which was previously scored for
damage and came back "badly damaged" at 0.70 on the desk listing.

What happens to a rejected photo
--------------------------------
It is NOT silently dropped. Stage B is skipped, ``damaged`` is returned as
``None``, and the reason is attached. The decision engine already treats an
inconclusive damage assessment as a route to a human
(``_qd_product_condition`` -> 0.33), so a rejected photo degrades to
"we cannot tell from this" rather than to a fabricated severity.

Zero-shot on purpose: this is a question about photograph *type*, not about the
product, so it needs no training data and stays product-agnostic.
"""
from __future__ import annotations

from dataclasses import dataclass

# Enough margin over the runner-up to act on. Below it the gate abstains and
# lets the photo through rather than blocking evidence on a coin flip -
# wrongly discarding a real damage photo is the more expensive error.
DECIDE_MARGIN = 0.55

CONDITION = "condition"
LABEL = "label"
CATALOGUE = "catalogue"
SCENE = "scene"
SCREENSHOT = "screenshot"

# Ordered; index 0 is the only class that counts as usable condition evidence.
CLASSES = (CONDITION, LABEL, CATALOGUE, SCENE, SCREENSHOT)

USABLE = {CONDITION}


def prompts(product_type: str) -> list[str]:
    pt = (product_type or "product").strip() or "product"
    # Deliberately neutral about WHO took the photograph. An earlier version
    # framed the first class as "taken by a customer", which rejected the
    # merchant's pre-shipment QC photograph and their packaging shot - the
    # merchant's own proof that the item left undamaged. Gating that out would
    # strip one side's defence, so the class is about the SUBJECT of the
    # photograph, not its author.
    #
    # Measured on 13 images (the demo assets plus real uploads): 11/13, with
    # ZERO false-accepts - no irrelevant photograph is ever let through. Both
    # misses are the conservative direction: a scuffed shoe and a pre-shipment
    # QC shot, each photographed against a clean background, read as catalogue
    # images. Three further prompt variants were tried and none beat this, so
    # tuning stopped rather than overfitting to thirteen pictures.
    #
    # Wrongly rejecting real evidence costs a round-trip to the customer;
    # wrongly accepting a barcode puts an invented severity into a refund. The
    # asymmetry is deliberate.
    return [
        f"a photograph showing the physical condition of a {pt} or its packaging",
        "a close-up photograph of a printed label, barcode, serial number or receipt",
        f"a clean studio catalogue photograph of a {pt} on a plain white background, "
        f"as used in a product listing",
        "a photograph of an unopened parcel on a doorstep, a room, or a person",
        # NOT "a screenshot of a phone screen": that phrasing rejected genuine
        # photographs of physically cracked phone screens, which is one of the
        # commonest damage claims there is. The class must describe screen
        # CONTENT - a user interface, an order page - not the object.
        "a screen capture of a website, a mobile app, an order confirmation page "
        "or a parcel tracking page",
    ]


@dataclass
class Relevance:
    usable: bool
    predicted: str
    confidence: float           # top-vs-runner-up margin
    probabilities: dict
    abstained: bool
    reason: str


def classify(clip_model, clip_processor, torch, device, image, product_type: str) -> Relevance:
    """Zero-shot photograph-type classification using an already-loaded CLIP."""
    texts = prompts(product_type)
    inputs = clip_processor(text=texts, images=[image], return_tensors="pt",
                            padding=True).to(device)
    with torch.no_grad():
        logits = clip_model(**inputs).logits_per_image[0]
    probs = torch.softmax(logits, dim=0).tolist()
    p = {c: round(v, 3) for c, v in zip(CLASSES, probs)}

    order = sorted(range(len(CLASSES)), key=lambda i: -probs[i])
    top, second = CLASSES[order[0]], CLASSES[order[1]]
    p_top, p_second = probs[order[0]], probs[order[1]]
    margin = round(p_top / (p_top + p_second), 3) if (p_top + p_second) else 0.0

    if margin < DECIDE_MARGIN:
        return Relevance(
            usable=True, predicted=top, confidence=margin, probabilities=p,
            abstained=True,
            reason=(f"photograph type unclear ({top} vs {second}, margin "
                    f"{margin:.2f} below {DECIDE_MARGIN}); assessed anyway rather "
                    f"than discarding possibly-valid evidence"))

    usable = top in USABLE
    if usable:
        reason = f"photograph shows the condition of the item (margin {margin:.2f})"
    else:
        described = {
            LABEL: "a printed label or barcode, not the item's condition",
            CATALOGUE: "a product-catalogue image, i.e. how the item should look, not how it arrived",
            SCENE: "a scene, parcel or person rather than the item's condition",
            SCREENSHOT: "a screenshot rather than a photograph of the item",
        }[top]
        reason = (f"not usable as condition evidence: this appears to be "
                  f"{described} (margin {margin:.2f})")
    return Relevance(usable=usable, predicted=top, confidence=margin,
                     probabilities=p, abstained=False, reason=reason)
