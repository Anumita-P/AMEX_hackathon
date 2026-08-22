#!/usr/bin/env python3
"""Build one damage model over every corpus we have.

Sources
-------
  AmexHack/frictionless-damage-corpus   phones, laptops, parcels   (real photos)
  Roboflow product_damage               + luggage, footwear        (real photos)

The Roboflow sets are the ones that matter most, for two reasons. They add the
product classes an Amex cardholder actually disputes - luggage and footwear -
and two of them carry an INTACT class. The previous AI-generated library had
only problem categories, which is exactly why it scored the base rate on real
photographs: a corpus with no negatives can recognise damage but never its
absence.

Per-image labels come from human annotations. Where an image carries several
annotations the most severe wins, because a case turns on the worst damage
present, not the average.

    python scripts/build_unified_damage_model.py
"""
from __future__ import annotations

import collections, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
RF = ROOT / "corpus" / "product_damage"
OUT = ROOT / "backend" / "app" / "models" / "vision" / "artifacts"
HF_DATASET = "AmexHack/frictionless-damage-corpus"
RANK = {"none": 0, "minor": 1, "moderate": 2, "severe": 3}
ORDER = ["none", "minor", "moderate", "severe"]


def roboflow_rows(cfg) -> list[dict]:
    rows = []
    for name, spec in cfg["datasets"].items():
        if spec.get("exclude_from_severity") or spec.get("layout") == "folder_per_class":
            continue
        classes = spec.get("classes", {})
        base = RF / name
        labels_file = next(base.rglob("labels_by_image.json"), None)
        if labels_file is None:
            print(f"  {name:32} no labels file, skipped"); continue
        labels = json.loads(labels_file.read_text())
        root = labels_file.parent
        kept = 0
        for rel, anns in labels.items():
            usable = [a for a in anns if a in classes and not classes[a].get("skip")]
            if not usable:
                continue
            worst = max(usable, key=lambda a: RANK[classes[a]["severity"]])
            path = root / rel
            if not path.is_file():
                continue
            rows.append({"path": str(path), "product": spec["product"],
                         "severity": classes[worst]["severity"],
                         "damaged": bool(classes[worst]["damaged"]),
                         "source": name, "class": worst, "split": "train"})
            kept += 1
        print(f"  {name:32} {kept:5} labelled images")
    return rows


def folder_rows(cfg) -> list[dict]:
    """Datasets laid out as one directory per class."""
    rows = []
    for name, spec in cfg["datasets"].items():
        if spec.get("layout") != "folder_per_class":
            continue
        root = ROOT / spec["root"]
        cap = spec.get("max_per_class")
        kept = 0
        for cls, meta in (spec.get("classes") or {}).items():
            if meta.get("skip"):
                continue
            d = root / cls
            if not d.is_dir():
                continue
            files = sorted(list(d.rglob("*.jpg")) + list(d.rglob("*.png")))
            if cap:
                files = files[:cap]
            for f in files:
                rows.append({"path": str(f), "product": spec["product"],
                             "severity": meta["severity"], "damaged": bool(meta["damaged"]),
                             "source": name, "class": cls, "split": "train"})
                kept += 1
        print(f"  {name:32} {kept:5} labelled images")
    return rows


def hf_rows() -> list[dict]:
    from huggingface_hub import hf_hub_download, list_repo_files
    cmap = json.load(open(hf_hub_download(HF_DATASET, "class_map.json", repo_type="dataset")))
    MVTEC = {"wood_scratch","wood_color","wood_liquid","wood_hole","wood_combined",
             "bent_lead","misplaced","cut_lead","damaged_case"}
    rows = []
    for f in list_repo_files(HF_DATASET, repo_type="dataset"):
        if not f.lower().endswith((".jpg",".png",".jpeg")): continue
        parts = f.split("/")
        if parts[0] not in ("train","val","test") or len(parts) < 2: continue
        cls = parts[1]
        if cls in MVTEC or cls not in cmap: continue
        rows.append({"remote": f, "product": "mixed", "severity": cmap[cls]["severity"],
                     "damaged": cmap[cls]["damaged"] == "yes", "source": "amexhack",
                     "class": cls, "split": "train" if parts[0]=="train" else "val"})
    print(f"  {'amexhack (phones/laptops/parcels)':32} {len(rows):5} labelled images")
    return rows


def main() -> int:
    import joblib, numpy as np, torch, yaml
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, classification_report
    from transformers import CLIPModel, CLIPProcessor

    cfg = yaml.safe_load((ROOT / "configuration" / "product_damage_map.yaml").read_text())
    print("assembling corpus:")
    rows = roboflow_rows(cfg) + folder_rows(cfg) + hf_rows()
    print(f"\n{len(rows)} images total")
    print("  by product :", dict(collections.Counter(r["product"] for r in rows)))
    print("  by severity:", dict(collections.Counter(r["severity"] for r in rows)))

    # hold out 20% of the Roboflow rows; keep the HF val split as-is
    rng = np.random.default_rng(42)
    for r in rows:
        if r["source"] != "amexhack":
            r["split"] = "val" if rng.random() < 0.2 else "train"

    dev = ("cuda" if torch.cuda.is_available()
           else "mps" if torch.backends.mps.is_available() else "cpu")
    clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(dev).eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    print(f"\nembedding {len(rows)} images on {dev} ...")

    X, keep = [], []
    for i, r in enumerate(rows):
        try:
            src = r.get("path") or hf_hub_download(HF_DATASET, r["remote"], repo_type="dataset")
            img = Image.open(src).convert("RGB")
        except Exception:
            continue
        inp = proc(images=[img], return_tensors="pt").to(dev)
        with torch.no_grad():
            o = clip.get_image_features(**inp)
        e = getattr(o, "pooler_output", None)
        e = e if e is not None else getattr(o, "image_embeds", o)
        X.append((e / e.norm(dim=-1, keepdim=True)).float().cpu().numpy().ravel())
        keep.append(r)
        if (i + 1) % 200 == 0:
            print(f"   {i+1}/{len(rows)}", end="\r", flush=True)
    print()

    X = np.vstack(X)
    y_bin = np.array([int(r["damaged"]) for r in keep])
    y_sev = np.array([r["severity"] for r in keep])
    split = np.array([r["split"] for r in keep])
    tr, va = split == "train", split == "val"
    print(f"train {tr.sum()}   held-out {va.sum()}")
    print("held-out balance:", dict(collections.Counter(y_sev[va])))

    binary = LogisticRegression(max_iter=3000).fit(X[tr], y_bin[tr])
    sev = LogisticRegression(max_iter=4000).fit(X[tr], y_sev[tr])
    p = binary.predict_proba(X[va])[:, 1]
    acc = float((binary.predict(X[va]) == y_bin[va]).mean())
    brier = float(brier_score_loss(y_bin[va], p))
    sev_acc = float((sev.predict(X[va]) == y_sev[va]).mean())

    print(f"\nUNIFIED HEAD")
    print(f"   binary accuracy   {acc:.4f}   (phones/laptops/parcels only: 0.9045)")
    print(f"   brier score       {brier:.4f}   (before: 0.0706)")
    print(f"   severity accuracy {sev_acc:.4f}   (before: 0.8010)")
    print("\n" + classification_report(y_sev[va], sev.predict(X[va]), zero_division=0))

    # per-product breakdown: an aggregate hides that it may be strong on phones
    # and weak on luggage, and a risk team will ask
    print(f"{'product':12}{'n':>6}{'binary':>9}{'severity':>10}")
    prods = np.array([r["product"] for r in keep])
    for prod in sorted(set(prods[va])):
        m = va & (prods == prod)
        if m.sum() < 10: continue
        print(f"{prod:12}{m.sum():>6}{(binary.predict(X[m])==y_bin[m]).mean():>9.3f}"
              f"{(sev.predict(X[m])==y_sev[m]).mean():>10.3f}")

    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump({"binary": binary, "severity": sev, "severities": ORDER,
                 "clip_model": "openai/clip-vit-large-patch14",
                 "products": sorted(set(prods)), "n_train": int(tr.sum()),
                 "licence": "Roboflow Universe + Apache-2.0/CC BY 4.0 sources"},
                OUT / "damage_head_unified.joblib")
    (ROOT / "evaluation" / "unified_head_report.json").write_text(json.dumps({
        "n_total": len(keep), "n_train": int(tr.sum()), "n_val": int(va.sum()),
        "binary_accuracy": acc, "brier": brier, "severity_accuracy": sev_acc,
        "by_product": dict(collections.Counter(prods)),
        "compare_previous": {"binary_accuracy": 0.9045, "brier": 0.0706, "severity_accuracy": 0.8010},
    }, indent=2))
    print(f"\nwritten {OUT / 'damage_head_unified.joblib'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
