"""Download + bucket the REAL damage-image corpus used to ground Stage B.

Every image fetched here is a real photograph with a human label. Nothing is
generated. Two sources, both public and credential-free:

  1. harshdadiya-wappnet/mobile_damage_diagnosis  (Apache-2.0)
     The Roboflow "Mobile Damage Diagnosis" set mirrored to HuggingFace:
     real phone/laptop screen photos in COCO detection format. We bucket each
     image by its single annotated class -> crack / scratch / dead_pixel /
     line_defect. Images carrying more than one class are skipped, because a
     classification folder can only assert one label honestly.

  2. aanish-usman/laptop-screen-damage-detection  (Roboflow Universe, CC BY 4.0)
     Real photographs of LAPTOP screens: crack / lines / fade / spot, plus a
     `Normal` class of intact laptops. This is the on-domain source for the
     flagship cracked-laptop demo case - the phone dataset above covers
     handheld devices, and a laptop photographed open on a desk is a
     different framing, scale and lighting regime.

     Roboflow requires an API key to export, so this source is OPT-IN:
       * if dataset_grounding/.sources/laptop_screen_damage/ exists it is used;
       * else if ROBOFLOW_API_KEY is set the export is downloaded and cached
         there (one export call, ~43 MB);
       * else the source is skipped with a warning and everything else still
         works. Grounding is then phone/tablet-only, which LIMITATIONS.md says.

  3. iot-project/damaged-package-detection v2  (Roboflow Universe, CC BY 4.0)
     Real photographs of shipping/retail boxes, ~500 damaged and ~500 intact.
     Same opt-in caching as source 2. NOTE the version: v3 and v4 set
     `omit: True` on every label remap, so their exports come back entirely
     "Unlabeled"; only v2 carries usable damaged/intact folders.

     This source exists to fix a specific observed failure. Without any
     packaging imagery, a product photographed inside its box - a flat grey
     panel surrounded by foam - was matched to the nearest thing the corpus
     knew, a screen with line defects, and confidently called damaged. Intact
     box images are what teach the model that packaging is not damage.

  4. Voxel51/mvtec-ad  (CC BY-NC-SA 4.0 - NON-COMMERCIAL, see docs/LIMITATIONS.md)
     MVTec AD, selected per-category through the dataset's own samples.json
     manifest so we download only the categories we need rather than 5.3 GB:
       * wood       -> furniture/timber surfaces + clean intact negatives
       * transistor -> intact electronics + damaged electronics

Why the negatives matter: source 1 contains NO undamaged images. Grounding on
damage-only data produces a model that answers "yes, damaged" to almost
anything, and in this pipeline that failure lands directly on the auto-refund
path. MVTec's `good` folders are the negatives.

Downloads are transient: every image is re-encoded to 384px JPEG (BLIP's input
resolution) and the raw download cache is deleted unless --keep-raw is passed.

Usage:
    python backend/app/models/vision/download_grounding_data.py
    python backend/app/models/vision/download_grounding_data.py --cap-per-class 250
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import io
import json
import os
import random
import shutil
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT_ROOT = ROOT / "dataset_grounding"

HF = "https://huggingface.co/datasets"
MDD = "harshdadiya-wappnet/mobile_damage_diagnosis"
MVTEC = "Voxel51/mvtec-ad"

# MVTec categories we actually pull (not the whole 5.3 GB benchmark).
MVTEC_CATEGORIES = ("wood", "transistor")

# What each source actually photographs. The runtime asks a fourth question -
# "is this a {product_type}?" - so the corpus has to carry a product type per
# image, or fine-tuning teaches the model to answer that question with damage
# vocabulary too. Written out as product_map.json for prepare_vqa_dataset.py.
PRODUCT_MDD = "phone"
PRODUCT_LAPTOP = "laptop"
PRODUCT_MVTEC = {"wood": "wooden surface", "transistor": "electronic component"}
PRODUCT_PARCEL = "package"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Roboflow source for parcel/packaging data. Version 2 specifically - see the
# module docstring for why v3/v4 are unusable.
RF_PARCEL = ("iot-project", "damaged-package-detection", 2)

# Folder name in the parcel export -> our folder name.
# Intact parcels get their OWN class rather than merging into `good`, so the
# box domain can be balanced independently. Merged into `good` they arrived
# 497-vs-250 against the damaged boxes, and the model duly learned "box =
# intact": damaged-parcel recall collapsed to 0.28 while screens stayed >0.94.
PARCEL_CLASS_FOLDER = {"damaged": "parcel_damaged", "intact": "parcel_intact"}

# Per-class caps that override --cap-per-class / --intact-cap. Balance within a
# visual domain matters more than the global damaged/intact ratio: a class the
# model can only ever see one side of becomes a class it answers by prior.
CLASS_CAP_OVERRIDE = {"parcel_damaged": 500, "parcel_intact": 500}

# Roboflow source for the laptop screen data (see module docstring).
RF_WORKSPACE, RF_PROJECT, RF_VERSION = "aanish-usman", "laptop-screen-damage-detection", 2

# COCO category name -> our folder name for the laptop set. `laptops` is a
# whole-object box present on most images and carries no condition
# information, so it is dropped rather than treated as a label.
LAPTOP_CLASS_FOLDER = {
    "Normal": "good",
    "crack": "laptop_crack",
    "lines": "laptop_lines",
    "fade": "laptop_fade",
    "spot": "laptop_spot",
}

# COCO category name -> our folder name. "crack-scratch-dent-deadpixel" is the
# dataset's unused umbrella class and is deliberately dropped.
MDD_CLASS_FOLDER = {
    "crack": "crack",
    "scratch": "scratch",
    "dead pixel": "dead_pixel",
    "Vertical Line Defect": "line_defect",
}

# MVTec defect label -> our folder name. `good` becomes the shared intact class.
MVTEC_CLASS_FOLDER = {
    ("wood", "good"): "good",
    ("wood", "scratch"): "wood_scratch",
    ("wood", "hole"): "wood_hole",
    ("wood", "color"): "wood_color",
    ("wood", "liquid"): "wood_liquid",
    ("wood", "combined"): "wood_combined",
    ("transistor", "good"): "good",
    ("transistor", "damaged_case"): "damaged_case",
    ("transistor", "bent_lead"): "bent_lead",
    ("transistor", "cut_lead"): "cut_lead",
    ("transistor", "misplaced"): "misplaced",
}

# Folder -> (damaged?, severity, description phrase). This is the grounding
# contract: it is what turns a real image label into VQA supervision, and it
# must stay consistent with the severity vocabulary the rule engine consumes
# (none | minor | moderate | severe).
CLASS_MAP = {
    "good":           {"damaged": "no",  "severity": "none",     "phrase": "no visible damage"},
    "scratch":        {"damaged": "yes", "severity": "minor",    "phrase": "surface scratches on the screen"},
    "dead_pixel":     {"damaged": "yes", "severity": "moderate", "phrase": "dead pixels on the display"},
    "line_defect":    {"damaged": "yes", "severity": "moderate", "phrase": "vertical line defects across the display"},
    "crack":          {"damaged": "yes", "severity": "severe",   "phrase": "a cracked screen with visible fracture lines"},
    "laptop_fade":    {"damaged": "yes", "severity": "minor",    "phrase": "faded discoloured patches on the laptop display"},
    "laptop_spot":    {"damaged": "yes", "severity": "moderate", "phrase": "dead spots on the laptop display"},
    "laptop_lines":   {"damaged": "yes", "severity": "moderate", "phrase": "vertical line defects across the laptop display"},
    "laptop_crack":   {"damaged": "yes", "severity": "severe",   "phrase": "a cracked laptop screen with visible fracture lines"},
    "parcel_damaged": {"damaged": "yes", "severity": "moderate", "phrase": "a crushed or torn shipping box"},
    "parcel_intact":  {"damaged": "no",  "severity": "none",     "phrase": "no visible damage"},
    "wood_scratch":   {"damaged": "yes", "severity": "minor",    "phrase": "surface scratches on the wooden surface"},
    "wood_color":     {"damaged": "yes", "severity": "moderate", "phrase": "discolouration of the wooden surface"},
    "wood_liquid":    {"damaged": "yes", "severity": "moderate", "phrase": "liquid staining on the wooden surface"},
    "wood_hole":      {"damaged": "yes", "severity": "moderate", "phrase": "a hole punctured in the wooden surface"},
    "wood_combined":  {"damaged": "yes", "severity": "severe",   "phrase": "multiple defects across the wooden surface"},
    "bent_lead":      {"damaged": "yes", "severity": "moderate", "phrase": "a bent lead on the electronic component"},
    "misplaced":      {"damaged": "yes", "severity": "moderate", "phrase": "a misaligned electronic component"},
    "cut_lead":       {"damaged": "yes", "severity": "severe",   "phrase": "a severed lead on the electronic component"},
    "damaged_case":   {"damaged": "yes", "severity": "severe",   "phrase": "a cracked casing on the electronic component"},
}

ATTRIBUTION = [
    {
        "name": "Mobile Damage Diagnosis",
        "hf_id": MDD,
        "origin": "Roboflow Universe (AbhinavPOC), mirrored to HuggingFace",
        "license": "Apache-2.0",
        "commercial_use": True,
        "content": "real photographs of damaged phone/laptop screens",
        "classes": sorted(MDD_CLASS_FOLDER.values()),
    },
    {
        "name": "Laptop Screen Damage Detection",
        "roboflow_id": f"{RF_WORKSPACE}/{RF_PROJECT}/{RF_VERSION}",
        "origin": "Roboflow Universe (AANISH USMAN)",
        "license": "CC BY 4.0",
        "commercial_use": True,
        "content": "real photographs of laptop screens, damaged and intact",
        "classes": sorted(set(LAPTOP_CLASS_FOLDER.values())),
        "note": "on-domain source for the cracked-laptop demo case",
    },
    {
        "name": "Damaged Package Detection",
        "roboflow_id": f"{RF_PARCEL[0]}/{RF_PARCEL[1]}/{RF_PARCEL[2]}",
        "origin": "Roboflow Universe (IoT Project)",
        "license": "CC BY 4.0",
        "commercial_use": True,
        "content": "real photographs of shipping/retail boxes, damaged and intact",
        "classes": sorted(set(PARCEL_CLASS_FOLDER.values())),
        "note": "supplies intact packaging - without it, products photographed "
                "in their box were misread as damaged displays",
    },
    {
        "name": "MVTec AD (wood, transistor)",
        "hf_id": MVTEC,
        "origin": "MVTec Software GmbH, mirrored to HuggingFace by Voxel51",
        "license": "CC BY-NC-SA 4.0",
        "commercial_use": False,
        "content": "real industrial photographs; intact (`good`) and defect images",
        "classes": sorted(set(MVTEC_CLASS_FOLDER.values())),
        "note": "NON-COMMERCIAL research licence. Recorded in docs/LIMITATIONS.md.",
    },
]


# --------------------------------------------------------------------------- #
# fetching
# --------------------------------------------------------------------------- #
def _get(url: str, retries: int = 3, timeout: int = 60) -> bytes:
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "frictionless-grounding/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as exc:  # transient network / rate limit
            last = exc
    raise RuntimeError(f"failed after {retries} attempts: {url}") from last


def _save_jpeg(raw: bytes, dest: Path, size: int) -> bool:
    """Re-encode to a `size`-px JPEG. Returns False if the bytes aren't an image."""
    from PIL import Image

    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return False
    img.thumbnail((size, size), Image.LANCZOS)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest, "JPEG", quality=88, optimize=True)
    return True


def _fetch_many(jobs: list[tuple[str, Path]], size: int, workers: int, label: str) -> int:
    """jobs = [(url, dest_path)]. Downloads in parallel, returns success count."""
    done = ok = 0

    def one(job):
        url, dest = job
        if dest.exists():
            return True
        try:
            return _save_jpeg(_get(url), dest, size)
        except Exception:
            return False

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for success in pool.map(one, jobs):
            done += 1
            ok += bool(success)
            if done % 100 == 0 or done == len(jobs):
                print(f"  [{label}] {done}/{len(jobs)} fetched ({ok} ok)", flush=True)
    return ok


# --------------------------------------------------------------------------- #
# source 1 - mobile damage (COCO -> class folders)
# --------------------------------------------------------------------------- #
def plan_mobile_damage(cache: Path) -> list[tuple[str, str, str, str]]:
    """Return [(folder, url, filename, product_type)] for single-class images."""
    plan = []
    for split in ("train", "valid", "test"):
        ann_url = f"{HF}/{MDD}/resolve/main/{split}/_annotations.coco.json"
        cached = cache / f"mdd_{split}.json"
        if not cached.exists():
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_bytes(_get(ann_url))
        coco = json.loads(cached.read_text())

        cats = {c["id"]: c["name"] for c in coco["categories"]}
        labels: dict[int, set] = collections.defaultdict(set)
        for a in coco["annotations"]:
            labels[a["image_id"]].add(cats[a["category_id"]])

        for img in coco["images"]:
            names = labels.get(img["id"], set())
            # Only images asserting exactly one mapped class become training
            # data; a multi-label image cannot honestly live in one folder.
            mapped = {MDD_CLASS_FOLDER[n] for n in names if n in MDD_CLASS_FOLDER}
            if len(mapped) != 1:
                continue
            folder = mapped.pop()
            plan.append((folder, f"{HF}/{MDD}/resolve/main/{split}/{img['file_name']}",
                         f"mdd_{split}_{img['id']}.jpg", PRODUCT_MDD))
    return plan


# --------------------------------------------------------------------------- #
# source 2 - laptop screens (Roboflow COCO export -> class folders)
# --------------------------------------------------------------------------- #
def _ensure_laptop_export(sources_dir: Path, api_key: str | None) -> Path | None:
    """Return the extracted Roboflow export directory, downloading if needed.

    The export is cached under dataset_grounding/.sources/ and NOT deleted with
    the transient cache, because re-exporting spends a Roboflow credit. The API
    key is read from the environment and is never written to disk.
    """
    local = sources_dir / "laptop_screen_damage"
    if (local / "train" / "_annotations.coco.json").exists():
        return local
    if not api_key:
        print("[laptop] SKIPPED - no cached export and ROBOFLOW_API_KEY not set.\n"
              "[laptop]   Grounding will cover phones/tablets but not laptops.\n"
              f"[laptop]   To include it: export ROBOFLOW_API_KEY=... (free key from\n"
              f"[laptop]   roboflow.com) and re-run; costs one export credit.")
        return None

    print(f"[laptop] exporting {RF_WORKSPACE}/{RF_PROJECT} v{RF_VERSION} from Roboflow ...")
    meta_url = (f"https://api.roboflow.com/{RF_WORKSPACE}/{RF_PROJECT}/{RF_VERSION}"
                f"/coco?api_key={api_key}")
    meta = json.loads(_get(meta_url, timeout=120))
    link = (meta.get("export") or {}).get("link")
    if not link:
        print(f"[laptop] SKIPPED - export failed: {str(meta)[:200]}")
        return None

    import zipfile

    local.mkdir(parents=True, exist_ok=True)
    zip_path = local / "_export.zip"
    zip_path.write_bytes(_get(link, timeout=900))
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(local)
    zip_path.unlink()
    print(f"[laptop] cached export -> {local}")
    return local


def plan_laptop_damage(sources_dir: Path, api_key: str | None) -> list[tuple[str, str, str, str]]:
    """[(folder, source path, filename, product_type)] for single-class laptop images."""
    root = _ensure_laptop_export(sources_dir, api_key)
    if root is None:
        return []

    plan = []
    for split in ("train", "valid", "test"):
        ann = root / split / "_annotations.coco.json"
        if not ann.exists():
            continue
        coco = json.loads(ann.read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        labels: dict[int, set] = collections.defaultdict(set)
        for a in coco["annotations"]:
            name = cats[a["category_id"]]
            if name in LAPTOP_CLASS_FOLDER:          # drops the `laptops` box
                labels[a["image_id"]].add(LAPTOP_CLASS_FOLDER[name])

        for img in coco["images"]:
            mapped = labels.get(img["id"], set())
            if len(mapped) != 1:
                continue                              # one honest label per folder
            folder = next(iter(mapped))
            src = root / split / img["file_name"]
            if src.exists():
                plan.append((folder, src.as_uri(),
                             f"laptop_{split}_{img['id']}.jpg", PRODUCT_LAPTOP))
    return plan


# --------------------------------------------------------------------------- #
# source 3 - parcels / packaging (Roboflow folder export)
# --------------------------------------------------------------------------- #
def _ensure_roboflow_folder(sources_dir: Path, name: str, ref: tuple,
                            api_key: str | None, fmt: str = "folder") -> Path | None:
    """Cached Roboflow export directory, downloading once if a key is present."""
    local = sources_dir / name
    if any(local.glob("*/*/")):
        return local
    if not api_key:
        print(f"[{name}] SKIPPED - no cached export and ROBOFLOW_API_KEY not set.")
        return None

    workspace, project, version = ref
    print(f"[{name}] exporting {workspace}/{project} v{version} from Roboflow ...")
    meta = json.loads(_get(
        f"https://api.roboflow.com/{workspace}/{project}/{version}/{fmt}"
        f"?api_key={api_key}", timeout=120))
    link = (meta.get("export") or {}).get("link")
    if not link:
        print(f"[{name}] SKIPPED - export failed: {str(meta)[:200]}")
        return None

    import zipfile

    local.mkdir(parents=True, exist_ok=True)
    zip_path = local / "_export.zip"
    zip_path.write_bytes(_get(link, timeout=900))
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(local)
    zip_path.unlink()
    print(f"[{name}] cached export -> {local}")
    return local


def plan_parcel_damage(sources_dir: Path, api_key: str | None) -> list[tuple[str, str, str, str]]:
    """[(folder, file uri, filename, product)] for the parcel folder export."""
    root = _ensure_roboflow_folder(sources_dir, "parcel_damage", RF_PARCEL, api_key)
    if root is None:
        return []

    plan = []
    for split_dir in sorted(d for d in root.iterdir() if d.is_dir()):
        for cls_dir in sorted(d for d in split_dir.iterdir() if d.is_dir()):
            folder = PARCEL_CLASS_FOLDER.get(cls_dir.name.lower())
            if folder is None:
                continue          # e.g. an "Unlabeled" bucket from a bad export
            for img in sorted(cls_dir.iterdir()):
                if img.suffix.lower() in IMG_EXTS:
                    plan.append((folder, img.as_uri(),
                                 f"parcel_{split_dir.name}_{img.stem[:40]}.jpg",
                                 PRODUCT_PARCEL))
    return plan


# --------------------------------------------------------------------------- #
# source 4 - MVTec (samples.json manifest -> selective per-file download)
# --------------------------------------------------------------------------- #
def plan_mvtec(cache: Path) -> list[tuple[str, str, str]]:
    cached = cache / "mvtec_samples.json"
    if not cached.exists():
        cached.parent.mkdir(parents=True, exist_ok=True)
        print("  [mvtec] fetching samples.json manifest ...", flush=True)
        cached.write_bytes(_get(f"{HF}/{MVTEC}/resolve/main/samples.json", timeout=180))
    samples = json.loads(cached.read_text())["samples"]

    plan = []
    for s in samples:
        cat = s["category"]["label"]
        if cat not in MVTEC_CATEGORIES:
            continue
        folder = MVTEC_CLASS_FOLDER.get((cat, s["defect"]["label"]))
        if folder is None:
            continue
        fp = s["filepath"]                      # e.g. data/data_7/041.png
        stem = fp.replace("/", "_").rsplit(".", 1)[0]
        plan.append((folder, f"{HF}/{MVTEC}/resolve/main/{fp}", f"{stem}.jpg",
                     PRODUCT_MVTEC[cat]))
    return plan


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT_ROOT), help="dataset root (default: dataset_grounding/)")
    ap.add_argument("--cap-per-class", type=int, default=250,
                    help="max images per DAMAGED class before splitting; past ~400 you "
                         "buy disk and training minutes, not accuracy (default: 250)")
    ap.add_argument("--intact-cap", type=int, default=0,
                    help="separate cap for the intact `good` class. The damaged classes "
                         "outnumber the intact ones many to one, so capping both at the "
                         "same number yields a damage-heavy set and a model that answers "
                         "'yes, damaged' to anything. 0 (default) means take every intact "
                         "image available.")
    ap.add_argument("--val-frac", type=float, default=0.2, help="stratified val fraction")
    ap.add_argument("--holdout", type=int, default=30,
                    help="images withheld from BOTH splits, for live demo (default: 30)")
    ap.add_argument("--size", type=int, default=384, help="JPEG long edge (BLIP input res)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--keep-raw", action="store_true", help="keep the raw download cache")
    ap.add_argument("--roboflow-key", default=None,
                    help="Roboflow API key for the laptop-screen source. Prefer the "
                         "ROBOFLOW_API_KEY environment variable; the key is never "
                         "written to disk either way.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    out = Path(args.out)
    staging = out / ".staging"
    cache = out / ".cache"

    print("[grounding] planning downloads ...", flush=True)
    api_key = args.roboflow_key or os.environ.get("ROBOFLOW_API_KEY")
    plan = (plan_mobile_damage(cache)
            + plan_laptop_damage(out / ".sources", api_key)
            + plan_parcel_damage(out / ".sources", api_key)
            + plan_mvtec(cache))

    # Cap per class BEFORE downloading, so the cap actually saves bandwidth.
    by_class: dict[str, list] = collections.defaultdict(list)
    product_by_file: dict[str, str] = {}
    for folder, url, fname, product in plan:
        by_class[folder].append((url, fname))
        product_by_file[fname] = product

    # Re-seed staging from a previous run's splits so a re-run only fetches
    # what is genuinely missing instead of pulling the whole corpus again.
    recovered = 0
    for split in ("train", "val", "holdout"):
        for f in (out / split).rglob("*.jpg"):
            dest = staging / f.parent.name / f.name
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dest)
                recovered += 1
    if recovered:
        print(f"[grounding] reusing {recovered} images already on disk")

    jobs, planned = [], {}
    # The planned filenames per class ARE the corpus. The split step below must
    # use exactly this set: staging can also hold images left over from an
    # earlier run whose random draw differed, and consuming those would silently
    # push classes past --cap-per-class and make the corpus unreproducible.
    selected: dict[str, set[str]] = {}
    for folder, items in sorted(by_class.items()):
        random.shuffle(items)
        is_intact = CLASS_MAP[folder]["damaged"] == "no"
        cap = CLASS_CAP_OVERRIDE.get(
            folder, (args.intact_cap or len(items)) if is_intact else args.cap_per_class)
        keep = items[:cap]
        planned[folder] = len(keep)
        selected[folder] = {fname for _, fname in keep}
        for url, fname in keep:
            jobs.append((url, staging / folder / fname))

    print(f"[grounding] {len(jobs)} images across {len(planned)} classes")
    for folder, n in sorted(planned.items()):
        print(f"    {folder:<16} {n:>4}   ({CLASS_MAP[folder]['severity']})")

    ok = _fetch_many(jobs, args.size, args.workers, "download")
    print(f"[grounding] {ok}/{len(jobs)} images available in staging")

    # ---- stratified split: holdout first, then 80/20 train/val -------------
    for split in ("train", "val", "holdout"):
        shutil.rmtree(out / split, ignore_errors=True)

    holdout_budget = args.holdout
    counts: dict[str, dict[str, int]] = {}
    classes = sorted(selected)

    # Spend the holdout budget on the biggest classes first: they can spare
    # images without thinning a split, and the demo wants recognisable
    # categories (cracked screens) rather than one sample of every rare defect.
    by_size = sorted(classes, key=lambda c: -len(selected[c]))

    for folder in by_size:
        files = sorted(f for f in (staging / folder).glob("*.jpg")
                       if f.name in selected[folder])
        random.shuffle(files)

        take = min(2, max(0, len(files) - 4), holdout_budget)
        hold, rest = files[:take], files[take:]
        holdout_budget -= len(hold)

        n_val = max(1, round(len(rest) * args.val_frac)) if len(rest) > 1 else 0
        val, train = rest[:n_val], rest[n_val:]

        for split, group in (("train", train), ("val", val), ("holdout", hold)):
            for f in group:
                dest = out / split / folder / f.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dest)
        counts[folder] = {"train": len(train), "val": len(val), "holdout": len(hold)}

    (out / "class_map.json").write_text(json.dumps(CLASS_MAP, indent=2))
    kept = {f: p for f, p in product_by_file.items()
            if any(f in selected[c] for c in selected)}
    (out / "product_map.json").write_text(json.dumps(kept, indent=2))

    n_train = sum(c["train"] for c in counts.values())
    n_val = sum(c["val"] for c in counts.values())
    n_hold = sum(c["holdout"] for c in counts.values())
    n_intact = sum(c["train"] + c["val"] for cls, c in counts.items()
                   if CLASS_MAP[cls]["damaged"] == "no")
    intact_pct = round(100 * n_intact / max(n_train + n_val, 1), 1)

    (out / "MANIFEST.json").write_text(json.dumps({
        "purpose": "Grounding corpus for Stage B damage VQA (BLIP) and the CLIP scoring head.",
        "all_images_are_real_photographs": True,
        "sources": ATTRIBUTION,
        "image_size_px": args.size,
        "cap_per_class": args.cap_per_class,
        "counts": counts,
        "totals": {"train": n_train, "val": n_val, "holdout": n_hold,
                   "intact": n_intact, "intact_pct": intact_pct},
    }, indent=2))

    print(f"\n[grounding] train={n_train}  val={n_val}  holdout={n_hold}")
    print(f"[grounding] intact (undamaged) = {n_intact} ({intact_pct}% of train+val)")
    if intact_pct < 25:
        print("[grounding] WARNING: intact images are under 25% of the set. A damage-heavy\n"
              "            training set produces a model that answers 'yes, damaged' to\n"
              "            almost anything - which in this pipeline lands on the auto-refund path.")

    shutil.rmtree(staging, ignore_errors=True)
    if not args.keep_raw:
        shutil.rmtree(cache, ignore_errors=True)

    print(f"[grounding] done -> {out}")
    print("[grounding] next: python backend/app/models/vision/prepare_vqa_dataset.py")


if __name__ == "__main__":
    main()
