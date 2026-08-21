"""Train a CALIBRATED damage classifier on frozen CLIP embeddings.

Division of labour, and the reason for it:

  * This CLIP head produces the SCORE / CONFIDENCE. It is a small logistic
    model over frozen embeddings, so it is deterministic, cheap, and - after
    isotonic/sigmoid calibration against a held-out split - its probabilities
    mean something. An "82% confident" that comes from here is a measured
    frequency, not a decoration.
  * The fine-tuned BLIP VQA model produces the DESCRIPTION ("cracked screen
    with visible fracture lines"). Generative text is the wrong place to get a
    number from.
  * The rule engine still DECIDES. Neither model decides anything.

Trains two heads on the same embeddings:
  - binary   : damaged vs intact          -> confidence for `has_damage`
  - severity : none/minor/moderate/severe -> severity_score

Writes `damage_head.joblib` plus an evaluation report with accuracy, the
calibration curve and Brier score - the numbers to have on hand when someone
asks what the confidence figure actually means.

Usage:
    python backend/app/models/vision/train_damage_head.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_DATA = ROOT / "dataset_grounding"
DEFAULT_OUT = Path(__file__).resolve().parent / "artifacts"
DEFAULT_REPORT = ROOT / "evaluation" / "damage_head_report.json"

CLIP_MODEL = "openai/clip-vit-large-patch14"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SEVERITIES = ["none", "minor", "moderate", "severe"]


def _as_embedding(out):
    """Normalise CLIP's image-feature return across transformers versions.

    Older releases return a plain tensor from `get_image_features`; 5.x returns
    a BaseModelOutputWithPooling whose `pooler_output` holds the projected
    embedding. Accept either rather than pinning the library version.
    """
    if hasattr(out, "pooler_output"):
        return out.pooler_output
    if hasattr(out, "image_embeds"):
        return out.image_embeds
    return out


def load_split(split_dir: Path, class_map: dict):
    """Return (paths, damaged 0/1, severity index)."""
    paths, y_bin, y_sev = [], [], []
    for cls_dir in sorted(d for d in split_dir.iterdir() if d.is_dir()):
        info = class_map.get(cls_dir.name.lower().strip())
        if info is None:
            print(f"[head]   skipping unmapped class {cls_dir.name}")
            continue
        for img in sorted(cls_dir.rglob("*")):
            if img.suffix.lower() in IMG_EXTS:
                paths.append(img)
                y_bin.append(1 if info["damaged"] == "yes" else 0)
                y_sev.append(SEVERITIES.index(info["severity"]))
    return paths, y_bin, y_sev


def embed(paths, batch_size: int = 32):
    """Frozen CLIP image embeddings. No gradients, no fine-tuning here."""
    import numpy as np
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[head] embedding {len(paths)} images with {CLIP_MODEL} on {device}")
    model = CLIPModel.from_pretrained(CLIP_MODEL).to(device).eval()
    proc = CLIPProcessor.from_pretrained(CLIP_MODEL)

    out = []
    for i in range(0, len(paths), batch_size):
        imgs = []
        for p in paths[i:i + batch_size]:
            try:
                imgs.append(Image.open(p).convert("RGB"))
            except Exception:
                imgs.append(Image.new("RGB", (224, 224)))
        inputs = proc(images=imgs, return_tensors="pt").to(device)
        with torch.no_grad():
            feats = _as_embedding(model.get_image_features(**inputs))
        feats = feats / feats.norm(dim=-1, keepdim=True)
        out.append(feats.cpu().numpy())
        print(f"  [head] {min(i + batch_size, len(paths))}/{len(paths)}", end="\r", flush=True)
    print()
    return np.vstack(out)


def main() -> None:
    import numpy as np
    import joblib
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, brier_score_loss, classification_report

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--report", default=str(DEFAULT_REPORT))
    args = ap.parse_args()

    data = Path(args.data)
    class_map = json.loads((data / "class_map.json").read_text(encoding="utf-8"))

    print("[head] loading train split")
    tr_paths, tr_bin, tr_sev = load_split(data / "train", class_map)
    print("[head] loading val split")
    va_paths, va_bin, va_sev = load_split(data / "val", class_map)
    if not tr_paths or not va_paths:
        raise SystemExit("empty train or val split - run download_grounding_data.py first")

    Xtr, Xva = embed(tr_paths), embed(va_paths)
    ytr_b, yva_b = np.array(tr_bin), np.array(va_bin)
    ytr_s, yva_s = np.array(tr_sev), np.array(va_sev)

    # Calibration is the entire point of this head: an uncalibrated logistic
    # score is a ranking, not a probability, and the UI displays a probability.
    print("[head] fitting calibrated binary head (damaged vs intact)")
    binary = CalibratedClassifierCV(
        LogisticRegression(max_iter=2000, class_weight="balanced"),
        method="sigmoid", cv=3).fit(Xtr, ytr_b)

    print("[head] fitting severity head")
    # multinomial is the default (and the only option) in scikit-learn >= 1.9;
    # passing multi_class= explicitly raises there, so don't.
    severity = LogisticRegression(max_iter=2000,
                                  class_weight="balanced").fit(Xtr, ytr_s)

    p_bin = binary.predict_proba(Xva)[:, 1]
    acc_bin = accuracy_score(yva_b, (p_bin >= 0.5).astype(int))
    brier = brier_score_loss(yva_b, p_bin)
    acc_sev = accuracy_score(yva_s, severity.predict(Xva))

    # Reliability curve: in each confidence bucket, how often were we right?
    bins = np.linspace(0, 1, 11)
    curve = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p_bin >= lo) & (p_bin < hi)
        if m.sum():
            curve.append({"bucket": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()),
                          "mean_confidence": round(float(p_bin[m].mean()), 3),
                          "actual_damaged_rate": round(float(yva_b[m].mean()), 3)})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"binary": binary, "severity": severity,
                 "severities": SEVERITIES, "clip_model": CLIP_MODEL},
                out / "damage_head.joblib")

    report = {
        "clip_model": CLIP_MODEL,
        "grounding_data": str(data),
        "n_train": len(tr_paths), "n_val": len(va_paths),
        "binary_accuracy": round(float(acc_bin), 4),
        "binary_brier_score": round(float(brier), 4),
        "severity_accuracy": round(float(acc_sev), 4),
        "calibration_curve": curve,
        "severity_report": classification_report(
            yva_s, severity.predict(Xva), labels=list(range(len(SEVERITIES))),
            target_names=SEVERITIES, output_dict=True, zero_division=0),
        "note": ("Brier score is the mean squared error of the probability; lower is "
                 "better and 0.25 is the score of always guessing 0.5. The calibration "
                 "curve is the honest basis for the confidence figure shown in the UI."),
    }
    rp = Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, indent=2))

    print(f"\n[head] binary accuracy   {acc_bin:.3f}   (Brier {brier:.3f})")
    print(f"[head] severity accuracy {acc_sev:.3f}")
    print(f"[head] saved -> {out / 'damage_head.joblib'}")
    print(f"[head] report -> {rp}")


if __name__ == "__main__":
    main()
