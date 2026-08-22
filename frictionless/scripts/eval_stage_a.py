#!/usr/bin/env python3
"""Does Stage A's category check hold up beyond a handful of demo photographs?

The threshold in clip_model.py was derived from 66 image/description pairs built
out of the demo assets. That is enough to catch a dimension that does nothing at
all; it is not enough to trust a decision boundary, and the margin it produced
was 0.018 wide.

This evaluates on the real labelled corpus (corpus/product_damage — thousands of
genuine photographs, foldered by product) and compares two ways of asking CLIP
the same question:

  RAW COSINE      image-to-text similarity against ONE description, thresholded.
                  What Stage A does today.

  SOFTMAX         image-to-text similarity against the transacted description AND
                  a set of distractors, then softmax. What the relevance gate
                  already does, which is why the gate reports 0.99 confidences
                  while raw cosine sits around 0.2.

CLIP is trained with a learned temperature (logit_scale ~100), so raw cosine is
compressed into a narrow band by construction. A threshold on it is a threshold
on an uncalibrated number; a softmax over candidates is the calibrated form of
the same comparison.

    python scripts/eval_stage_a.py --per-class 150
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

CORPUS = ROOT / "corpus" / "product_damage"

# folder -> the product it actually shows. Two folders map to laptops and two to
# footwear, so the evaluation is over four product categories, not seven.
CLASSES = {
    "broken-laptop-parts": "laptop",
    "laptop-damage-detection-testing": "laptop",
    "broken-luggages": "suitcase",
    "suitcase-k5v1s": "suitcase",
    "cracked-screen-vvrtv": "phone",
    "segmentation-of-shoe-defects": "shoe",
    "shoe-logo": "shoe",
}

DESCRIPTIONS = {
    "laptop":   "a laptop computer with an aluminium chassis",
    "suitcase": "a suitcase or travel bag with a handle",
    "phone":    "a smartphone with a glass touchscreen display",
    "shoe":     "a leather shoe",
}

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}


def collect(per_class: int, seed: int = 11) -> dict[str, list[Path]]:
    random.seed(seed)
    by_product: dict[str, list[Path]] = {}
    for folder, product in CLASSES.items():
        d = CORPUS / folder
        if not d.exists():
            continue
        files = [p for p in d.rglob("*") if p.suffix.lower() in IMG_EXT]
        random.shuffle(files)
        by_product.setdefault(product, []).extend(files[:per_class])
    return by_product


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=150,
                    help="images sampled per SOURCE FOLDER")
    ap.add_argument("--out", default="evaluation/stage_a_eval.json")
    args = ap.parse_args()

    from app.models.vision.factory import get_vision

    vision = get_vision()
    if getattr(vision, "mode", "demo") != "real":
        print("Stage A is not running a real model; nothing to evaluate.")
        return 1

    by_product = collect(args.per_class)
    total = sum(len(v) for v in by_product.values())
    products = sorted(by_product)
    print(f"evaluating {total} real photographs across {len(products)} products: "
          f"{', '.join(f'{p}={len(by_product[p])}' for p in products)}\n")

    torch = vision.torch
    cos = torch.nn.functional.cosine_similarity
    # One text embedding per candidate description, computed once.
    # Same caption template the adapter uses, so the evaluation measures what
    # actually ships rather than a bare description it never sees.
    from app.models.vision.clip_model import PRODUCT_CAPTION
    text_emb = {p: vision._embed(texts=[PRODUCT_CAPTION.format(DESCRIPTIONS[p])])[1]
                for p in products}

    from app.models.vision.clip_model import CATEGORY_THRESHOLD

    rows = []
    for product, files in by_product.items():
        for i, f in enumerate(files):
            try:
                img, _ = vision._embed(images=[str(f)])
            except Exception:
                continue
            sims = {p: float(cos(img, text_emb[p])) for p in products}
            rows.append({"file": str(f.relative_to(ROOT)), "true": product, "sims": sims})
            if (len(rows) % 100) == 0:
                print(f"  {len(rows)}/{total}…", flush=True)

    if not rows:
        print("no images read")
        return 1

    # ---- method 1: raw cosine against the TRUE description, thresholded -----
    correct_sims = [r["sims"][r["true"]] for r in rows]
    wrong_sims = [s for r in rows for p, s in r["sims"].items() if p != r["true"]]
    tp = sum(1 for s in correct_sims if s >= CATEGORY_THRESHOLD)
    fp = sum(1 for s in wrong_sims if s >= CATEGORY_THRESHOLD)
    raw_acc = (tp + (len(wrong_sims) - fp)) / (len(correct_sims) + len(wrong_sims))

    # ---- method 2: softmax over all candidate descriptions -----------------
    import math

    def softmax(d: dict[str, float], temp: float = 100.0) -> dict[str, float]:
        # CLIP's own logit scale. Raw cosine is compressed by design; this is
        # the scaling the model was trained under.
        z = {k: v * temp for k, v in d.items()}
        m = max(z.values())
        e = {k: math.exp(v - m) for k, v in z.items()}
        t = sum(e.values())
        return {k: v / t for k, v in e.items()}

    argmax_right = 0
    probs_true = []
    for r in rows:
        pr = softmax(r["sims"])
        r["probs"] = pr
        best = max(pr, key=pr.get)
        argmax_right += (best == r["true"])
        probs_true.append(pr[r["true"]])
    sm_acc = argmax_right / len(rows)

    print("\n" + "=" * 74)
    print(f"RAW COSINE (what Stage A does today, threshold {CATEGORY_THRESHOLD})")
    print(f"  correct pairings   n={len(correct_sims):5}  "
          f"min {min(correct_sims):+.3f}  mean {sum(correct_sims)/len(correct_sims):+.3f}  max {max(correct_sims):+.3f}")
    print(f"  wrong pairings     n={len(wrong_sims):5}  "
          f"min {min(wrong_sims):+.3f}  mean {sum(wrong_sims)/len(wrong_sims):+.3f}  max {max(wrong_sims):+.3f}")
    print(f"  overlap            {'YES' if max(wrong_sims) >= min(correct_sims) else 'no'}"
          f"   (highest wrong {max(wrong_sims):+.3f} vs lowest correct {min(correct_sims):+.3f})")
    print(f"  true accepted      {tp}/{len(correct_sims)} ({tp/len(correct_sims):.1%})")
    print(f"  false accepted     {fp}/{len(wrong_sims)} ({fp/len(wrong_sims):.1%})")
    print(f"  balanced accuracy  {raw_acc:.1%}")

    # Where should the threshold actually sit? A false REJECT costs the card
    # member their strongest evidence (product_condition drops from ~+0.79 to
    # +0.10); a false ACCEPT is still filtered by the relevance gate upstream and
    # has to survive Stage B finding damage. The costs are not symmetric, so the
    # sweep reports both rates rather than one accuracy figure.
    print("\n  threshold sweep")
    print(f"    {'cut':>6} {'true accept':>12} {'false accept':>13} {'balanced':>10}")
    for cut in [round(0.05 + 0.01 * i, 2) for i in range(21)]:
        t = sum(1 for s_ in correct_sims if s_ >= cut)
        f = sum(1 for s_ in wrong_sims if s_ >= cut)
        bal = (t + (len(wrong_sims) - f)) / (len(correct_sims) + len(wrong_sims))
        star = "  <-- current" if abs(cut - CATEGORY_THRESHOLD) < 1e-9 else ""
        print(f"    {cut:6.2f} {t/len(correct_sims):11.1%} {f/len(wrong_sims):13.1%} "
              f"{bal:9.1%}{star}")

    print(f"\nSOFTMAX over {len(products)} candidate descriptions (the calibrated form)")
    print(f"  argmax accuracy    {sm_acc:.1%}")
    print(f"  p(true) mean       {sum(probs_true)/len(probs_true):.3f}")
    print(f"  p(true) median     {sorted(probs_true)[len(probs_true)//2]:.3f}")
    for cut in (0.5, 0.7, 0.9):
        kept = [p for p in probs_true if p >= cut]
        print(f"  p(true) >= {cut}      {len(kept)}/{len(probs_true)} ({len(kept)/len(probs_true):.1%})")

    print("\nper-product argmax accuracy")
    for p in products:
        sub = [r for r in rows if r["true"] == p]
        hit = sum(1 for r in sub if max(r["probs"], key=r["probs"].get) == p)
        print(f"  {p:10} {hit}/{len(sub)}  ({hit/len(sub):.1%})")
    print("=" * 74)

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "n": len(rows), "products": products,
        "threshold": CATEGORY_THRESHOLD,
        "raw_cosine": {"balanced_accuracy": raw_acc,
                       "true_accept_rate": tp / len(correct_sims),
                       "false_accept_rate": fp / len(wrong_sims),
                       "correct_min": min(correct_sims), "wrong_max": max(wrong_sims)},
        "softmax": {"argmax_accuracy": sm_acc,
                    "p_true_mean": sum(probs_true) / len(probs_true)},
        "rows": rows[:200],
    }, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
