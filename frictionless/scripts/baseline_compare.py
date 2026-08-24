#!/usr/bin/env python3
"""Baseline harness: run every curated case under one AI_MODE and record the
full decision trace, so two modes (or two code versions) can be diffed.

Why this exists
---------------
The vision stage feeds `severity_score` and `confidence` straight into
`scoring.strength_for_image` -> `decision._qd_product_condition` -> the final
score. In DEMO mode those numbers are hand-curated in `models/vision/mock.py`;
in REAL mode they come from CLIP + BLIP-VQA. If the two disagree, the headline
results only hold in DEMO mode. This script measures that gap instead of
assuming it.

Usage
-----
    python scripts/baseline_compare.py run --mode demo
    python scripts/baseline_compare.py run --mode real
    python scripts/baseline_compare.py compare \
        evaluation/baseline_demo.json evaluation/baseline_real.json

Each `run` builds its OWN throwaway database, so runs never contaminate each
other or the demo DB the app serves.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The curated cases carry a ground_truth block written independently of the
# engine. It -- not the DEMO run -- is the correct yardstick: DEMO is a
# hand-tuned reference, so scoring REAL against it rewards imitating the
# hand-tuning rather than being right. Mapping matches scripts/run_evaluation.py.
FAIR_TO_ACTIONS = {
    "CARD_MEMBER": {"AUTO_APPROVE"},
    "CARD_MEMBER_AFTER_PROOF": {"AUTO_APPROVE", "REQUEST_MORE_EVIDENCE"},
    "MERCHANT": {"AUTO_DENY", "REPRESENT"},
    "HUMAN_REVIEW": {"ESCALATE_TO_ANALYST", "REQUEST_MORE_EVIDENCE"},
}


def _ground_truth() -> dict:
    cases = json.loads((ROOT / "data" / "curated_cases.json").read_text())["cases"]
    return {c["case_no"]: c.get("ground_truth", {}) for c in cases}


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
def cmd_run(args: argparse.Namespace) -> int:
    db_path = ROOT / "data" / f"baseline_{args.mode}.db"
    out_path = Path(args.out) if args.out else ROOT / "evaluation" / f"baseline_{args.mode}.json"

    # AI_MODE and DISPUTE_DB are read at import time by app.config, so they must
    # be set before `app` is imported anywhere in this process.
    os.environ["AI_MODE"] = args.mode
    os.environ["DISPUTE_DB"] = str(db_path)
    os.environ["PIPELINE_FAST"] = "1"          # no demo stage pacing

    print(f"[1/3] building fresh database -> {db_path}")
    for f in (db_path, Path(str(db_path) + "-wal"), Path(str(db_path) + "-shm")):
        f.unlink(missing_ok=True)
    build = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_db.py"), "--db", str(db_path)],
        cwd=ROOT, capture_output=True, text=True, env=os.environ.copy())
    if build.returncode != 0:
        print(build.stdout, build.stderr, sep="\n")
        return 1
    print("      " + build.stdout.strip())

    sys.path.insert(0, str(ROOT / "backend"))
    from app import config, db                                  # noqa: E402
    from app.services import pipeline                           # noqa: E402
    from app.system_info import resolve_ai_mode                 # noqa: E402
    from app.models.vision.factory import vision_info           # noqa: E402
    from app.models.classification.factory import get_classifier  # noqa: E402

    conn = db.connect(str(db_path))
    cases = db.q(conn, "SELECT id, case_no, demo_key, description FROM disputes "
                       "WHERE curated=1 ORDER BY case_no")
    print(f"[2/3] running {len(cases)} curated cases in AI_MODE={args.mode}")

    clf = get_classifier()
    truth = _ground_truth()
    records = []
    for c in cases:
        result = pipeline.run_pipeline_sync(conn, c["id"])
        dec, cls = result["decision"], result["classification"]

        images = []
        for ev in result["events"]:
            if ev["stage"] != "image_analysis":
                continue
            for img in ev["result"]["images"]:
                ver, dmg = img["verification"], img["damage"]
                images.append({
                    "title": img["title"],
                    "similarity": ver.get("similarity"),
                    "image_similarity": ver.get("image_similarity"),
                    "text_similarity": ver.get("text_similarity"),
                    "threshold": ver.get("threshold"),
                    "match": ver.get("match"),
                    "damaged": dmg.get("damaged"),
                    "severity": dmg.get("severity"),
                    "severity_score": dmg.get("severity_score"),
                    "damage_confidence": dmg.get("confidence"),
                    "stage_a": img["models"].get("product_verification", {}),
                    "stage_b": img["models"].get("damage_assessment", {}),
                })

        gt = truth.get(c["case_no"], {})
        fair = gt.get("fair_outcome")
        records.append({
            "ground_truth_type": gt.get("true_type"),
            "fair_outcome": fair,
            "type_correct": (gt.get("true_type") == cls["type_code"]) if gt.get("true_type") else None,
            "outcome_correct": (dec["action"] in FAIR_TO_ACTIONS.get(fair, set())) if fair else None,
            "case_no": c["case_no"],
            "demo_key": c["demo_key"],
            "internal_type": cls["type_code"],
            "classification_confidence": cls["confidence"],
            "classification_mode": cls["mode"],
            "score": dec["score"],
            "action": dec["action"],
            "raw_action": dec["raw_action"],
            "confidence": dec["confidence"],
            "refund_amount": dec["refund_amount"],
            "contributions": {k: v["contribution"] for k, v in dec["contributions"].items()},
            "signals": {k: v["signal"] for k, v in dec["contributions"].items()},
            "completeness": result["collection"]["weighted_completeness"],
            "missing_critical": result["collection"]["missing_critical"],
            "integrity_flag": result["integrity"]["flag"],
            "images": images,
        })
        mark = ""
        if records[-1]["outcome_correct"] is not None:
            mark = "  OK " if records[-1]["outcome_correct"] else "  <-- WRONG vs ground truth"
            if records[-1]["type_correct"] is False:
                mark += f" (type: expected {gt['true_type']})"
        print(f"      {c['case_no']}  {cls['type_code']:6}  "
              f"score {dec['score']:+.3f}  {dec['action']:22}  conf {dec['confidence']:.2f}{mark}")

    payload = {
        "requested_mode": args.mode,
        "effective": resolve_ai_mode(),
        "classification_backend": {"model": clf.name, "mode": clf.mode},
        "vision_backend": vision_info(),
        "cases": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    conn.close()

    scored = [r for r in records if r["outcome_correct"] is not None]
    if scored:
        oc = sum(r["outcome_correct"] for r in scored)
        tc = sum(1 for r in scored if r["type_correct"])
        payload_gt = {"n": len(scored), "outcome_correct": oc, "type_correct": tc}
        payload["ground_truth_score"] = payload_gt
        print(f"\n      GROUND TRUTH  outcome {oc}/{len(scored)}   type {tc}/{len(scored)}")

    v = payload["vision_backend"]
    print(f"[3/3] wrote {out_path}")
    print(f"      classification : {clf.name} ({clf.mode})")
    print(f"      stage A vision : {v['stages']['A']['model']} ({v['stages']['A']['mode']})")
    print(f"      stage B vision : {v['stages']['B']['model']} ({v['stages']['B']['mode']})")
    return 0


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------
def cmd_compare(args: argparse.Namespace) -> int:
    a = json.loads(Path(args.left).read_text(encoding="utf-8"))
    b = json.loads(Path(args.right).read_text(encoding="utf-8"))
    la, lb = a["requested_mode"], b["requested_mode"]

    by_a = {c["case_no"]: c for c in a["cases"]}
    by_b = {c["case_no"]: c for c in b["cases"]}

    def backend(p, stage):
        s = p["vision_backend"]["stages"][stage]
        return f"{s['model']} ({s['mode']})"

    print(f"\n{'':14}{la:<34}{lb:<34}")
    print(f"{'classifier':14}"
          f"{a['classification_backend']['model'] + ' (' + a['classification_backend']['mode'] + ')':<34}"
          f"{b['classification_backend']['model'] + ' (' + b['classification_backend']['mode'] + ')':<34}")
    print(f"{'stage A':14}{backend(a, 'A'):<34}{backend(b, 'A'):<34}")
    print(f"{'stage B':14}{backend(b, 'B'):<34}{backend(b, 'B'):<34}")

    hdr = (f"\n{'case':14}{'type ' + la:<11}{'type ' + lb:<11}"
           f"{la + ' score':>13}{lb + ' score':>13}{'Δscore':>9}   "
           f"{la + ' action':<24}{lb + ' action':<24}")
    print(hdr)
    print("-" * len(hdr))

    flips, deltas, misclassified = [], [], []
    for case_no in sorted(set(by_a) | set(by_b)):
        ca, cb = by_a.get(case_no), by_b.get(case_no)
        if not ca or not cb:
            print(f"{case_no:14}{'':7}{'(missing in one run)':>40}")
            continue
        d = cb["score"] - ca["score"]
        deltas.append(abs(d))
        flip = ca["action"] != cb["action"]
        if flip:
            flips.append((case_no, ca["action"], cb["action"]))
        mis = ca["internal_type"] != cb["internal_type"]
        if mis:
            misclassified.append((case_no, ca["internal_type"], cb["internal_type"]))
        print(f"{case_no:14}{ca['internal_type']:<11}{cb['internal_type']:<11}"
              f"{ca['score']:>13.3f}{cb['score']:>13.3f}"
              f"{d:>+9.3f}   {ca['action']:<24}{cb['action']:<24}"
              f"{'  <-- FLIP' if flip else ''}{'  <-- TYPE' if mis else ''}")

    n = len(deltas)
    print(f"\naction agreement : {n - len(flips)}/{n}"
          f"   ({100 * (n - len(flips)) / n:.0f}%)" if n else "no comparable cases")
    if deltas:
        print(f"mean |Δscore|    : {sum(deltas) / len(deltas):.3f}"
              f"   max |Δscore| : {max(deltas):.3f}")
    print(f"type agreement   : {n - len(misclassified)}/{n}")
    for p_, lbl in ((a, la), (b, lb)):
        g = p_.get("ground_truth_score")
        if g:
            print(f"vs GROUND TRUTH {lbl:<5}: outcome {g['outcome_correct']}/{g['n']}"
                  f"   type {g['type_correct']}/{g['n']}")
    for case_no, x, y in flips:
        print(f"  FLIP {case_no}: {x} -> {y}")
    for case_no, x, y in misclassified:
        print(f"  TYPE {case_no}: {x} -> {y}")

    # classification confidence vs the gate that decides "needs a human"
    gate = 0.65
    for p, lbl in ((a, la), (b, lb)):
        confs = [c["classification_confidence"] for c in p["cases"]]
        below = sum(1 for x in confs if x < gate)
        print(f"cls confidence {lbl:<5}: min {min(confs):.2f} max {max(confs):.2f} "
              f"| below gate {gate}: {below}/{len(confs)}")

    # per-image vision deltas: the root cause of any score movement
    print(f"\n{'case / image':46}{'similarity':>24}{'severity_score':>24}{'confidence':>24}")
    print("-" * 118)
    for case_no in sorted(set(by_a) & set(by_b)):
        for ia, ib in zip(by_a[case_no]["images"], by_b[case_no]["images"]):
            label = f"{case_no} / {ia['title'][:26]}"
            sim = f"{ia['similarity']} -> {ib['similarity']}"
            sev = f"{ia['severity_score']} -> {ib['severity_score']}"
            cnf = f"{ia['damage_confidence']} -> {ib['damage_confidence']}"
            print(f"{label:46}{sim:>24}{sev:>24}{cnf:>24}")

    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run all curated cases under one AI_MODE")
    r.add_argument("--mode", choices=("demo", "real", "auto"), required=True)
    r.add_argument("--out", default=None)
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("compare", help="diff two baseline JSON files")
    c.add_argument("left")
    c.add_argument("right")
    c.set_defaults(func=cmd_compare)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
