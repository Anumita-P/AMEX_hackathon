#!/usr/bin/env python3
"""Retrain the damage head WITHOUT the non-commercial classes.

The existing head is unusable in production, not because of its accuracy but
because of its licence: its corpus includes MVTec AD (CC BY-NC-SA 4.0), and
share-alike propagates to anything trained on it. A bank cannot ship those
weights.

The other three sources are permissive - Mobile Damage Diagnosis (Apache-2.0),
Laptop Screen Damage Detection (CC BY 4.0), Damaged Package Detection - so
dropping the MVTec classes yields a commercially clean head. This measures what
that costs in accuracy.

Same recipe as the original: frozen CLIP ViT-L/14 image features, logistic
regression for damaged/not and for 4-class severity. Frozen encoder plus a
fitted linear head is deliberate - every prediction stays traceable to features
a human can probe, and the head retrains in seconds when labels change.

    python scripts/train_clean_damage_head.py
"""
from __future__ import annotations

import collections, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
DATASET = "AmexHack/frictionless-damage-corpus"
OUT = ROOT / "backend" / "app" / "models" / "vision" / "artifacts"

# MVTec AD classes: CC BY-NC-SA, share-alike -> excluded.
MVTEC = {"wood_scratch", "wood_color", "wood_liquid", "wood_hole", "wood_combined",
         "bent_lead", "misplaced", "cut_lead", "damaged_case"}
UNDAMAGED = {"good", "parcel_intact"}


def main() -> int:
    import joblib, numpy as np, torch
    from huggingface_hub import hf_hub_download, list_repo_files
    from PIL import Image
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, classification_report
    from transformers import CLIPModel, CLIPProcessor

    class_map = json.load(open(hf_hub_download(DATASET, "class_map.json", repo_type="dataset")))
    files = [f for f in list_repo_files(DATASET, repo_type="dataset")
             if f.lower().endswith((".jpg", ".png", ".jpeg"))
             and f.split("/")[0] in ("train", "val", "test")]
    kept = [f for f in files if f.split("/")[1] not in MVTEC]
    print(f"{len(files)} images -> {len(kept)} after excluding {len(MVTEC)} MVTec classes "
          f"({len(files) - len(kept)} dropped)")

    dev = ("cuda" if torch.cuda.is_available()
           else "mps" if torch.backends.mps.is_available() else "cpu")
    clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(dev).eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    print(f"embedding on {dev} ...")

    X, y_bin, y_sev, split = [], [], [], []
    for i, rel in enumerate(kept):
        cls = rel.split("/")[1]
        meta = class_map.get(cls)
        if meta is None:
            continue
        try:
            img = Image.open(hf_hub_download(DATASET, rel, repo_type="dataset")).convert("RGB")
        except Exception:
            continue
        inp = proc(images=[img], return_tensors="pt").to(dev)
        with torch.no_grad():
            o = clip.get_image_features(**inp)
        e = getattr(o, "pooler_output", None)
        e = e if e is not None else getattr(o, "image_embeds", o)
        X.append((e / e.norm(dim=-1, keepdim=True)).float().cpu().numpy().ravel())
        y_bin.append(0 if cls in UNDAMAGED else 1)
        y_sev.append(meta["severity"])
        split.append(rel.split("/")[0])
        if (i + 1) % 100 == 0:
            print(f"   {i+1}/{len(kept)}", end="\r", flush=True)
    print()

    X = np.vstack(X); y_bin = np.array(y_bin); y_sev = np.array(y_sev); split = np.array(split)
    tr = split == "train"; va = ~tr
    print(f"train {tr.sum()}  held-out {va.sum()}")
    print("class balance (held-out):", dict(collections.Counter(y_sev[va])))

    binary = LogisticRegression(max_iter=2000, C=1.0).fit(X[tr], y_bin[tr])
    sev = LogisticRegression(max_iter=3000, C=1.0).fit(X[tr], y_sev[tr])

    p = binary.predict_proba(X[va])[:, 1]
    acc = float((binary.predict(X[va]) == y_bin[va]).mean())
    brier = float(brier_score_loss(y_bin[va], p))
    sev_acc = float((sev.predict(X[va]) == y_sev[va]).mean())
    print(f"\nCOMMERCIALLY CLEAN HEAD (no MVTec)")
    print(f"   binary accuracy   {acc:.4f}   (original with MVTec: 0.8777)")
    print(f"   brier score       {brier:.4f}   (original: 0.1030)")
    print(f"   severity accuracy {sev_acc:.4f}   (original: 0.7524)")
    print("\n" + classification_report(y_sev[va], sev.predict(X[va]), zero_division=0))

    order = ["none", "minor", "moderate", "severe"]
    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump({"binary": binary, "severity": sev, "severities": order,
                 "clip_model": "openai/clip-vit-large-patch14",
                 "licence": "CC BY 4.0 / Apache-2.0 sources only - commercially usable",
                 "excluded_classes": sorted(MVTEC)}, OUT / "damage_head_clean.joblib")
    (ROOT / "evaluation" / "damage_head_clean_report.json").write_text(json.dumps({
        "excluded": sorted(MVTEC), "n_train": int(tr.sum()), "n_val": int(va.sum()),
        "binary_accuracy": acc, "brier": brier, "severity_accuracy": sev_acc,
        "compare_original": {"binary_accuracy": 0.8777, "brier": 0.103, "severity_accuracy": 0.7524},
        "licence": "commercially usable",
    }, indent=2))
    print(f"\nwritten {OUT / 'damage_head_clean.joblib'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
