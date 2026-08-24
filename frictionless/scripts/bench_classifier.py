#!/usr/bin/env python3
"""Benchmark any zero-shot checkpoint against our labelled cases.

Two sets, deliberately kept apart:

  TUNE     data/curated_cases.json            8 cases the demo was built around
  HOLD-OUT evaluation/classification_holdout.json
                                             18 cases hand-written to differ in
                                             phrasing from BOTH the curated
                                             cases and the 36 synthetic templates

HOLD-OUT is the number that matters. TUNE is reported only to show how much a
model is helped by having seen this exact phrasing style.

Usage
-----
    python scripts/bench_classifier.py                       # current default
    python scripts/bench_classifier.py --model <hf-checkpoint>
    python scripts/bench_classifier.py --compare A B [C ...] # side by side
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))


def _load_sets():
    from app import config  # noqa: F401
    cur = json.loads((ROOT / "data" / "curated_cases.json").read_text())["cases"]
    demo = {c["case_no"]: c["internal_type"]
            for c in json.loads((ROOT / "evaluation" / "baseline_demo.json").read_text())["cases"]}
    tune = [(c["description"], demo[c["case_no"]], c["case_no"]) for c in cur]
    hold = [(c["text"], c["true_type"], f"H{i:02d}") for i, c in enumerate(
        json.loads((ROOT / "evaluation" / "classification_holdout.json").read_text())["cases"], 1)]
    return tune, hold


def _score(model_ckpt: str, tune, hold, verbose=False):
    from app.models.classification.grounded import GroundedZeroShotClassifier
    clf = GroundedZeroShotClassifier(checkpoint=model_ckpt)
    out = {"checkpoint": model_ckpt, "name": clf.name, "device": clf.device, "sets": {}, "rows": []}
    for label, data in (("tune", tune), ("holdout", hold)):
        t = c = 0
        for text, exp, cid in data:
            r = clf.classify(text)
            type_ok = r.type_code == exp
            cat_ok = r.type_code.split("-")[0] == exp.split("-")[0]
            t += type_ok
            c += cat_ok
            out["rows"].append({"set": label, "id": cid, "expected": exp, "got": r.type_code,
                                "confidence": r.confidence, "type_ok": type_ok, "cat_ok": cat_ok})
            if verbose and label == "holdout" and not type_ok:
                print(f"    miss {cid}: expected {exp}, got {r.type_code} "
                      f"(conf {r.confidence:.2f}){'  [category OK]' if cat_ok else ''}")
        out["sets"][label] = {"n": len(data), "type": t, "category": c}
    return out


def _gate_curve(rows):
    hold = [r for r in rows if r["set"] == "holdout"]
    print(f"\n  {'gate':>6}{'n above':>9}{'type acc above':>17}{'cat acc above':>16}{'n below':>9}")
    for g in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
        ab = [r for r in hold if r["confidence"] >= g]
        if not ab:
            print(f"  {g:>6.2f}{0:>9}{'-':>17}{'-':>16}{len(hold):>9}")
            continue
        ta = 100 * sum(r["type_ok"] for r in ab) / len(ab)
        ca = 100 * sum(r["cat_ok"] for r in ab) / len(ab)
        t_cell = f'{sum(r["type_ok"] for r in ab)}/{len(ab)} ({ta:.0f}%)'
        c_cell = f'{sum(r["cat_ok"] for r in ab)}/{len(ab)} ({ca:.0f}%)'
        print(f"  {g:>6.2f}{len(ab):>9}{t_cell:>17}{c_cell:>16}{len(hold) - len(ab):>9}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="a single HF checkpoint to score")
    ap.add_argument("--compare", nargs="+", default=None, help="two or more checkpoints")
    ap.add_argument("--out", default=str(ROOT / "evaluation" / "classifier_bench.json"))
    args = ap.parse_args()

    tune, hold = _load_sets()
    from app.models.classification.grounded import DEFAULT_CHECKPOINT
    models = args.compare or [args.model or DEFAULT_CHECKPOINT]

    results = []
    for m in models:
        print(f"\n=== {m} ===")
        print("  loading (first run downloads weights)...")
        r = _score(m, tune, hold, verbose=True)
        results.append(r)
        s = r["sets"]
        print(f"  device {r['device']}")
        print(f"  TUNE    (8, seen phrasing)  type {s['tune']['type']}/8   category {s['tune']['category']}/8")
        print(f"  HOLDOUT (18, fresh wording) type {s['holdout']['type']}/18  "
              f"category {s['holdout']['category']}/18   <-- the number that matters")
        _gate_curve(r["rows"])

    if len(results) > 1:
        print(f"\n\n{'checkpoint':46}{'HOLD type':>11}{'HOLD cat':>10}{'TUNE type':>11}")
        print("-" * 78)
        for r in results:
            s = r["sets"]
            ht = f'{s["holdout"]["type"]}/18'
            hc = f'{s["holdout"]["category"]}/18'
            tt = f'{s["tune"]["type"]}/8'
            print(f"{r['checkpoint'][:44]:46}{ht:>11}{hc:>10}{tt:>11}")

    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwritten: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
