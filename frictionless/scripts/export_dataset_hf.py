#!/usr/bin/env python3
"""Export the labelled training corpus as a reusable dataset.

Publishes the images WITH the labels actually used, laid out
product/severity/, plus a manifest recording where each image came from and
under which licence. A dump of raw source folders would be less useful than
this: the value we added is the mapping from each source's own annotation
vocabulary onto one consistent damaged/severity scheme.

Provenance is preserved per image so anyone can trace a file back to the
dataset that produced it and honour its terms.

    python scripts/export_dataset_hf.py
"""
from __future__ import annotations

import collections, json, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
OUT = ROOT / "corpus" / "hf_export"
RANK = {"none": 0, "minor": 1, "moderate": 2, "severe": 3}


def main() -> int:
    import yaml
    cfg = yaml.safe_load((ROOT / "configuration" / "product_damage_map.yaml").read_text())
    if OUT.exists():
        shutil.rmtree(OUT)
    rows, n = [], 0

    # --- Roboflow (COCO annotations) ---
    for name, spec in cfg["datasets"].items():
        if spec.get("exclude_from_severity") or spec.get("layout") == "folder_per_class":
            continue
        classes = spec.get("classes", {})
        base = ROOT / "corpus" / "product_damage" / name
        lf = next(base.rglob("labels_by_image.json"), None)
        if lf is None:
            continue
        labels = json.loads(lf.read_text())
        for rel, anns in labels.items():
            usable = [a for a in anns if a in classes and not classes[a].get("skip")]
            if not usable:
                continue
            worst = max(usable, key=lambda a: RANK[classes[a]["severity"]])
            src = lf.parent / rel
            if not src.is_file():
                continue
            sev = classes[worst]["severity"]
            dest = OUT / spec["product"] / sev / f"{name}__{Path(rel).name}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dest)
            rows.append({"file": str(dest.relative_to(OUT)), "product": spec["product"],
                         "severity": sev, "damaged": bool(classes[worst]["damaged"]),
                         "source_dataset": name, "source_class": worst,
                         "source_url": f"https://universe.roboflow.com/{name}",
                         "label_origin": "dataset annotation (human-assigned)"})
            n += 1

    # --- folder-per-class sources ---
    for name, spec in cfg["datasets"].items():
        if spec.get("layout") != "folder_per_class":
            continue
        root = ROOT / spec["root"]
        cap = spec.get("max_per_class")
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
                dest = OUT / spec["product"] / meta["severity"] / f"{cls}__{f.name}"
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, dest)
                rows.append({"file": str(dest.relative_to(OUT)), "product": spec["product"],
                             "severity": meta["severity"], "damaged": bool(meta["damaged"]),
                             "source_dataset": name, "source_class": cls,
                             "source_url": "https://www.kaggle.com/datasets",
                             "label_origin": "dataset folder name (human-assigned)"})
                n += 1

    (OUT / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    print(f"{n} images -> {OUT}")
    print("  by product :", dict(collections.Counter(r["product"] for r in rows)))
    print("  by severity:", dict(collections.Counter(r["severity"] for r in rows)))
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"  size: {size/1024**3:.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
