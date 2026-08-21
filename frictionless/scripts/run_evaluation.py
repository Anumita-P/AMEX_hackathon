#!/usr/bin/env python3
"""Evaluation against ground truth (synthetic dataset).

Ground truth is read ONLY here - never by the decision engine.
Measures (mechanism-level, synthetic data):
  1. classification agreement with constructed true types
  2. decision agreement with constructed fair outcomes
Writes evaluation/results.json
"""
from __future__ import annotations

import json

import _common  # noqa: F401
from app import config, db
from app.engines import classifier

conn = db.connect()

rows = db.q(conn, """SELECT d.id, d.description, d.dropdown_selection, d.internal_type,
                            d.decision_action, g.true_type, g.fair_outcome
                     FROM disputes d JOIN ground_truth g ON g.dispute_id=d.id
                     WHERE d.demo_key='synthetic'""")

n = len(rows)
cls_match = 0
dec_match = 0
auto_total = 0
auto_correct = 0
confusion: dict[str, int] = {}

FAIR_TO_ACTIONS = {
    "CARD_MEMBER": {"AUTO_APPROVE"},
    "CARD_MEMBER_AFTER_PROOF": {"AUTO_APPROVE", "REQUEST_MORE_EVIDENCE"},
    "MERCHANT": {"AUTO_DENY", "REPRESENT"},
    "HUMAN_REVIEW": {"ESCALATE_TO_ANALYST", "REQUEST_MORE_EVIDENCE"},
}

for r in rows:
    out = classifier.run(r["description"], r["dropdown_selection"] or None)
    if out["type_code"] == r["true_type"]:
        cls_match += 1
    else:
        key = f"{r['true_type']}->{out['type_code']}"
        confusion[key] = confusion.get(key, 0) + 1
    if r["decision_action"] in FAIR_TO_ACTIONS.get(r["fair_outcome"], set()):
        dec_match += 1
    # safety metric: when the system DOES auto-decide, is the direction right?
    if r["decision_action"] in ("AUTO_APPROVE", "AUTO_DENY", "REPRESENT"):
        auto_total += 1
        ok = ({"CARD_MEMBER", "CARD_MEMBER_AFTER_PROOF"} if r["decision_action"] == "AUTO_APPROVE"
              else {"MERCHANT"})
        if r["fair_outcome"] in ok:
            auto_correct += 1

results = {
    "dataset": "synthetic (10,000 records, seeded RNG 42)",
    "records_evaluated": n,
    "classification": {
        "model": "DeterministicClassifier (DEMO MODE)",
        "accuracy": round(cls_match / n, 4),
        "note": "Lexical-semantic baseline on template descriptions. The real deployment uses "
                "BART-large-MNLI zero-shot (target ~80% zero-shot, 95%+ after fine-tuning per the design doc).",
        "top_confusions": dict(sorted(confusion.items(), key=lambda kv: -kv[1])[:8]),
    },
    "decision": {
        "strict_agreement_with_fair_outcome": round(dec_match / n, 4),
        "auto_decision_count": auto_total,
        "auto_decision_direction_precision": round(auto_correct / auto_total, 4) if auto_total else None,
        "note": "Strict agreement is low BY DESIGN: the engine is cost-asymmetric and prefers "
                "ESCALATE / REQUEST_MORE_EVIDENCE over risking a wrong automatic decision. The "
                "safety metric measures direction-correctness of decisions the system actually automates.",
        "mapping": {k: sorted(v) for k, v in FAIR_TO_ACTIONS.items()},
    },
    "ground_truth_isolation": "ground_truth table is read only by this script and never by engines/",
    "disclaimer": "All figures are mechanism-level results on synthetic data, not real-world accuracy.",
}
config.ROOT.joinpath("evaluation").mkdir(exist_ok=True)
out_path = config.ROOT / "evaluation" / "results.json"
out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
print(json.dumps(results, indent=2))
print(f"\nwrote {out_path}")
