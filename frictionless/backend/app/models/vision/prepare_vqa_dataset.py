"""Convert the REAL labelled damage-image corpus into VQA training triplets.

Input is what `download_grounding_data.py` produced:

    dataset_grounding/
        train/<class_name>/*.jpg
        val/<class_name>/*.jpg
        class_map.json          # class -> (damaged?, severity, phrase)

The images and their damage labels are real photographs with human labels.
Only the question/answer TEXT is templated from those labels - the standard
way to build VQA supervision from a classification dataset, and the honest
description of it: we are not inventing damage, we are phrasing a real label
as a question and an answer.

The questions come from `vqa_questions.py`, the same module the runtime adapter
imports, so training and inference phrasing cannot drift apart.

Output:
    data/vqa_damage/train.jsonl
    data/vqa_damage/val.jsonl
Each line: {"image": "<abs path>", "question": "...", "answer": "..."}

Usage:
    python backend/app/models/vision/prepare_vqa_dataset.py
    python backend/app/models/vision/prepare_vqa_dataset.py --data dataset_grounding
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

# This file runs as a standalone script, so the package-relative import the
# runtime adapter uses is not available. Import the shared question strings
# from the same directory instead - one definition, never two.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vqa_questions import (QUESTION_SET_VERSION, Q_DAMAGED,  # noqa: E402
                           Q_DESCRIBE, Q_SEVERITY, consistency_question)

# Product types used for the consistency question. A negative is drawn from
# this set so the model learns the question is a genuine yes/no about the
# object, not another prompt for damage vocabulary.
PRODUCT_TYPES = ["phone", "laptop", "wooden surface", "electronic component", "package"]

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

ROOT = Path(__file__).resolve().parents[4]

# Starter mapping used only when the corpus has no class_map.json (i.e. the
# folders were assembled by hand rather than by download_grounding_data.py).
DEFAULT_CLASS_MAP = {
    "good":        {"damaged": "no",  "severity": "none",     "phrase": "no visible damage"},
    "intact":      {"damaged": "no",  "severity": "none",     "phrase": "no visible damage"},
    "undamaged":   {"damaged": "no",  "severity": "none",     "phrase": "no visible damage"},
    "scratch":     {"damaged": "yes", "severity": "minor",    "phrase": "surface scratches"},
    "dent":        {"damaged": "yes", "severity": "moderate", "phrase": "a dent in the body"},
    "dead_pixel":  {"damaged": "yes", "severity": "moderate", "phrase": "dead pixels on the display"},
    "crack":       {"damaged": "yes", "severity": "severe",   "phrase": "a cracked screen with visible fracture lines"},
    "broken":      {"damaged": "yes", "severity": "severe",   "phrase": "broken components"},
}


def load_class_map(root: Path) -> dict:
    f = root / "class_map.json"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(DEFAULT_CLASS_MAP, indent=2))
        print(f"[prep] wrote starter class map -> {f}  (EDIT to match your folders)")
    return json.loads(f.read_text(encoding="utf-8"))


def triplets_for(img: Path, info: dict, product: str | None = None):
    """Supervision for one image.

    Intact images deliberately skip the severity and description questions:
    asking a model to describe damage on an undamaged item teaches it to
    invent damage.

    The consistency question is included whenever the product type is known,
    with one matching (yes) and one mismatched (no) example. Without it,
    fine-tuning on damage questions alone teaches the model to answer EVERY
    question with damage vocabulary - it starts replying "a cracked screen"
    to "is this a laptop?", and the product_consistent flag the wrong-item
    scoring path depends on becomes meaningless.
    """
    p = str(img.resolve())
    yield {"image": p, "question": Q_DAMAGED, "answer": info["damaged"]}
    if info["damaged"] == "yes":
        yield {"image": p, "question": Q_SEVERITY, "answer": info["severity"]}
        yield {"image": p, "question": Q_DESCRIBE, "answer": info["phrase"]}
    if product:
        yield {"image": p, "question": consistency_question(product), "answer": "yes"}
        others = [t for t in PRODUCT_TYPES if t != product]
        if others:
            yield {"image": p, "question": consistency_question(random.choice(others)),
                   "answer": "no"}


def load_product_map(root: Path) -> dict:
    """filename -> product type, written by download_grounding_data.py."""
    f = root / "product_map.json"
    if not f.exists():
        print("[prep] no product_map.json - consistency questions will be SKIPPED.\n"
              "[prep]   Re-run download_grounding_data.py to generate it, or the "
              "fine-tuned model\n[prep]   will answer 'is this a <product>?' with "
              "damage vocabulary.")
        return {}
    return json.loads(f.read_text(encoding="utf-8"))


def build_split(split_dir: Path, class_map: dict, out_file: Path,
                product_map: dict) -> tuple[int, int]:
    if not split_dir.exists():
        print(f"[prep] {split_dir} missing - skipped")
        return 0, 0

    rows, skipped, per_class = [], set(), collections.Counter()
    n_images = 0
    for cls_dir in sorted(d for d in split_dir.iterdir() if d.is_dir()):
        key = cls_dir.name.lower().strip()
        info = class_map.get(key)
        if info is None:
            skipped.add(cls_dir.name)
            continue
        for img in sorted(cls_dir.rglob("*")):
            if img.suffix.lower() in IMG_EXTS:
                n_images += 1
                per_class[key] += 1
                rows.extend(triplets_for(img, info, product_map.get(img.name)))

    random.shuffle(rows)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    answers = collections.Counter(r["answer"] for r in rows if r["question"] == Q_DAMAGED)
    print(f"[prep] {out_file}: {len(rows)} triplets from {n_images} images "
          f"(damaged={answers.get('yes', 0)} intact={answers.get('no', 0)})")
    if skipped:
        print(f"[prep]   WARNING unmapped classes skipped: {sorted(skipped)}"
              f"  -> add them to class_map.json and re-run")
    return len(rows), n_images


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "dataset_grounding"))
    ap.add_argument("--out", default=str(ROOT / "data" / "vqa_damage"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)

    root, out = Path(args.data), Path(args.out)
    if not root.exists():
        raise SystemExit(f"{root} not found - run download_grounding_data.py first")

    class_map = load_class_map(root)
    product_map = load_product_map(root)
    n_tr, img_tr = build_split(root / "train", class_map, out / "train.jsonl", product_map)
    n_va, img_va = build_split(root / "val", class_map, out / "val.jsonl", product_map)

    if n_tr == 0:
        raise SystemExit("No triplets produced - check the folder layout and class_map.json")
    if n_va == 0:
        raise SystemExit("No validation triplets - the fine-tune cannot select a best "
                         "checkpoint and the confidence figure would be decoration")

    (out / "prepare_meta.json").write_text(json.dumps({
        "source_corpus": str(root),
        "n_train_triplets": n_tr, "n_val_triplets": n_va,
        "n_train_images": img_tr, "n_val_images": img_va,
        "classes": sorted(class_map),
        "question_set_version": QUESTION_SET_VERSION,
        "questions": {"damaged": Q_DAMAGED, "severity": Q_SEVERITY, "describe": Q_DESCRIBE},
    }, indent=2))

    print(f"[prep] done. Next: python backend/app/models/vision/finetune_blip_vqa.py")


if __name__ == "__main__":
    main()
