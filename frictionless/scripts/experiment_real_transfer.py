#!/usr/bin/env python3
"""Do our AI-generated reference library and zero-shot prompts transfer to REAL photographs?

Everything this project has measured about vision so far was measured on
AI-GENERATED images: the demo assets are synthetic, and so is the reference
library built from JoyCN. That is a weak footing, because real card members
submit real photographs.

AmexHack/frictionless-damage-corpus provides 638 held-out REAL photographs with
human class labels. This scores three methods on the same images:

  1. k-NN over our AI-generated reference library  (does synthetic transfer?)
  2. our CLIP zero-shot prompts                    (no training distribution)
  3. the trained calibrated head                   (its own held-out set)

Method 3 is on home turf - this is the set its published numbers come from - so
it is a reference point, not a fair contest. The question being answered is
whether 1 and 2 survive contact with real photographs.

    python scripts/experiment_real_transfer.py --limit 200
"""
from __future__ import annotations

import argparse, collections, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
DATASET = "AmexHack/frictionless-damage-corpus"
LIB = ROOT / "corpus" / "damage_reference"

# class -> (damaged, severity), from the corpus's own class_map
UNDAMAGED = {"good", "parcel_intact"}
PRODUCT_OF = {"crack": "phone", "dead_pixel": "phone", "line_defect": "phone", "scratch": "phone",
              "good": "laptop", "laptop_crack": "laptop", "laptop_fade": "laptop",
              "laptop_lines": "laptop", "laptop_spot": "laptop",
              "parcel_damaged": "parcel", "parcel_intact": "parcel"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="cap images per class (0 = all)")
    ap.add_argument("--out", default=str(ROOT / "evaluation" / "real_transfer.json"))
    args = ap.parse_args()

    import joblib, numpy as np, torch
    from huggingface_hub import hf_hub_download, list_repo_files
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    from app.models.vision.clip_damage_model import CLIPZeroShotDamageModel, CLASSES as ZS

    files = [f for f in list_repo_files(DATASET, repo_type="dataset")
             if f.startswith(("val/", "test/")) and f.lower().endswith((".jpg", ".png", ".jpeg"))]
    by_class = collections.defaultdict(list)
    for f in files:
        by_class[f.split("/")[1]].append(f)
    if args.limit:
        by_class = {k: v[:args.limit] for k, v in by_class.items()}
    total = sum(len(v) for v in by_class.values())
    print(f"scoring {total} held-out REAL photographs across {len(by_class)} classes")

    dev = ("cuda" if torch.cuda.is_available()
           else "mps" if torch.backends.mps.is_available() else "cpu")
    clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(dev).eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    head = joblib.load(hf_hub_download("AmexHack/frictionless-dispute-ai",
                       "backend/app/models/vision/artifacts/damage_head.joblib"))
    sev_names = head["severities"]

    lib_rows = {r["id"]: r for r in map(json.loads, (LIB / "manifest.jsonl").read_text().splitlines()) if r}
    lib_ids = json.loads((LIB / "index_ids.json").read_text())
    lib_vecs = np.load(LIB / "embeddings.npy")
    zs = CLIPZeroShotDamageModel()

    def embed(img):
        inp = proc(images=[img], return_tensors="pt").to(dev)
        with torch.no_grad():
            o = clip.get_image_features(**inp)
        e = getattr(o, "pooler_output", None)
        e = e if e is not None else getattr(o, "image_embeds", o)
        return (e / e.norm(dim=-1, keepdim=True)).float().cpu().numpy()

    res = {"knn": {"tp": 0, "n": 0}, "zeroshot": {"tp": 0, "n": 0}, "head": {"tp": 0, "n": 0}}
    knn_cats = collections.defaultdict(collections.Counter)
    done = 0
    for cls, paths in sorted(by_class.items()):
        truth_damaged = cls not in UNDAMAGED
        pt = PRODUCT_OF.get(cls, "product")
        for rel in paths:
            try:
                img = Image.open(hf_hub_download(DATASET, rel, repo_type="dataset")).convert("RGB")
            except Exception:
                continue
            X = embed(img)

            # 1. k-NN over the AI-generated library
            sims = lib_vecs @ X.ravel()
            top = int(np.argmax(sims))
            cat = lib_rows[lib_ids[top]]["category"]
            knn_cats[cls][cat] += 1
            # every library category is a PROBLEM category -> it can only ever
            # vote "damaged"; that is the structural flaw, measured here
            res["knn"]["tp"] += (truth_damaged is True)
            res["knn"]["n"] += 1

            # 2. our zero-shot prompts
            d = zs.assess_pil(img, pt) if hasattr(zs, "assess_pil") else None
            if d is None:
                inp = proc(text=zs_prompts(pt), images=[img], return_tensors="pt", padding=True).to(dev)
                with torch.no_grad():
                    p = torch.softmax(clip(**inp).logits_per_image[0], dim=0).tolist()
                pred_damaged = ZS[int(np.argmax(p))] in ("severe", "minor")
            else:
                pred_damaged = bool(d.damaged)
            res["zeroshot"]["tp"] += (pred_damaged == truth_damaged)
            res["zeroshot"]["n"] += 1

            # 3. the trained head (home turf)
            pdam = float(head["binary"].predict_proba(X)[0][1])
            res["head"]["tp"] += ((pdam >= 0.5) == truth_damaged)
            res["head"]["n"] += 1

            done += 1
            if done % 25 == 0:
                print(f"   {done}/{total}", end="\r", flush=True)
    print()

    print(f"\n{'method':46}{'binary accuracy':>18}")
    print("-" * 66)
    labels = {"knn": "k-NN over our AI-GENERATED library",
              "zeroshot": "our CLIP zero-shot prompts",
              "head": "trained calibrated head (its own held-out set)"}
    for k in ("knn", "zeroshot", "head"):
        n = res[k]["n"] or 1
        print(f"{labels[k]:46}{res[k]['tp']}/{res[k]['n']} ({100*res[k]['tp']/n:.1f}%)".rjust(18 + 46 - 46 + 18))
    base = sum(1 for c, v in by_class.items() for _ in v if c not in UNDAMAGED)
    print(f"\nbase rate (always say 'damaged'): {base}/{total} ({100*base/total:.1f}%)")

    print("\nwhat our AI-generated library retrieves for each REAL class:")
    for cls in sorted(knn_cats):
        top3 = ", ".join(f"{c} {n}" for c, n in knn_cats[cls].most_common(3))
        print(f"   {cls:18} -> {top3}")

    Path(args.out).write_text(json.dumps(
        {"results": res, "knn_categories": {k: dict(v) for k, v in knn_cats.items()},
         "total": total, "base_rate_damaged": base}, indent=2))
    print(f"\nwritten {args.out}")
    return 0


def zs_prompts(pt):
    from app.models.vision.clip_damage_model import class_prompts
    return class_prompts(pt)


if __name__ == "__main__":
    raise SystemExit(main())
