#!/usr/bin/env python3
"""Pull product-damage datasets from Roboflow Universe into the reference corpus.

Why these products
------------------
The corpus so far is phones, laptops and parcels. Amex skews affluent and toward
travel and high-value retail, so the disputes that matter are electronics,
luggage, footwear and furniture - not groceries. The public anomaly-detection
datasets usually recommended for this (VisA, GoodsAD) are candles, cashews,
macaroni and supermarket packaging, which look nothing like an Amex chargeback.

These are object-detection and instance-segmentation projects, so Roboflow does
not offer `folder` export. They are pulled as COCO instead, and per-image labels
are derived from the human annotations - which is richer than folder names,
because every image also carries the REGION the annotator marked as damaged.
The labels still come from people, never from a model: labelling a reference
corpus with the same encoder that later grounds against it would be circular.

The API key is read from the environment (see .env, git-ignored) and never
written into this file.

    python scripts/fetch_roboflow_corpus.py --list
    python scripts/fetch_roboflow_corpus.py
"""
from __future__ import annotations

import argparse, json, os, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
OUT = ROOT / "corpus" / "product_damage"

# workspace, project, version, product class, what it contributes
SOURCES = [
    ("try-nla4s", "shoe-logo", 1, "shoe", "footwear, logo/brand region"),
    ("shoe-defect-detection", "segmentation-of-shoe-defects", None, "shoe", "footwear defects"),
    ("workspace-ak2jv", "broken-luggages", None, "luggage", "damaged luggage"),
    ("mingrui-yu", "suitcase-k5v1s", None, "luggage", "suitcases, largely INTACT"),
    ("detection-bc2gz", "cracked-screen-vvrtv", None, "phone", "cracked screens"),
    ("team-ks", "broken-laptop-parts", None, "laptop", "broken laptop components"),
    ("jzharov", "furniture-q5tkw", None, "furniture", "furniture"),
    ("supcom-tgghe", "laptop-fronts", None, "laptop", "laptop fronts, largely INTACT"),
    ("laptop-damage-detection-trtwv", "laptop-damage-detection-testing", None, "laptop",
     "laptop damage - the weakest severity class needs exactly this"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", default=None)
    args = ap.parse_args()

    if args.list:
        print(f"{'workspace':26}{'project':34}{'product':10}contributes")
        for ws, pr, v, prod, note in SOURCES:
            print(f"{ws:26}{pr:34}{prod:10}{note}")
        return 0

    # load .env without adding a dependency
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, _, v = line.partition("=")
                os.environ.setdefault(k.strip(), v.strip())
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        print("ROBOFLOW_API_KEY not set (put it in .env, which is git-ignored)")
        return 1

    from roboflow import Roboflow
    rf = Roboflow(api_key=key)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []

    for ws, proj, ver, product, note in SOURCES:
        if args.only and args.only != proj:
            continue
        dest = OUT / proj
        if dest.exists() and any(dest.rglob("*.jpg")):
            print(f"  {proj:34} already present, skipping")
            continue
        print(f"  {proj:34} downloading ...", flush=True)
        try:
            p = rf.workspace(ws).project(proj)
            versions = p.versions()
            if not versions:
                print(f"     no published version"); continue
            v = p.version(ver) if ver else versions[0]
            got = v.download("coco", location=str(dest), overwrite=False)
            loc = Path(got.location)
            n = len(list(loc.rglob("*.jpg"))) + len(list(loc.rglob("*.png")))
            classes = set()
            per_image = {}
            for ann_file in loc.rglob("_annotations.coco.json"):
                try:
                    ann = json.loads(ann_file.read_text())
                except Exception:
                    continue
                cats = {c["id"]: c["name"] for c in ann.get("categories", [])}
                imgs = {i["id"]: i["file_name"] for i in ann.get("images", [])}
                classes |= set(cats.values())
                for a in ann.get("annotations", []):
                    name = cats.get(a["category_id"])
                    fn = imgs.get(a["image_id"])
                    if name and fn:
                        per_image.setdefault(f"{ann_file.parent.name}/{fn}", set()).add(name)
            (loc / "labels_by_image.json").write_text(
                json.dumps({k: sorted(v) for k, v in per_image.items()}, indent=2))
            classes = sorted(classes)
            print(f"     {n} images, {len(per_image)} annotated, classes: {', '.join(classes[:8])}")
            manifest.append({"workspace": ws, "project": proj, "product_class": product,
                             "note": note, "images": n, "annotated": len(per_image),
                             "classes": classes,
                             "location": str(Path(got.location).relative_to(ROOT)),
                             "source_url": f"https://universe.roboflow.com/{ws}/{proj}",
                             "label_origin": "dataset folder names (human-assigned)"})
        except Exception as exc:
            print(f"     FAILED {type(exc).__name__}: {exc}")

    if manifest:
        mf = OUT / "sources.json"
        prev = json.loads(mf.read_text()) if mf.exists() else []
        seen = {m["project"] for m in manifest}
        mf.write_text(json.dumps([m for m in prev if m["project"] not in seen] + manifest, indent=2))
        print(f"\n{sum(m['images'] for m in manifest)} images across "
              f"{len(manifest)} datasets -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
