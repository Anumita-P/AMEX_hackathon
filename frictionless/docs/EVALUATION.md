# Evaluation

**All evaluation data is synthetic; claims are mechanism-level, not real-world accuracy.**

## Datasets (kept separate by design)

| Dataset | Purpose | Location |
|---|---|---|
| Curated demo cases (8) | presentation, live demo | `data/curated_cases.json` |
| Synthetic evaluation set (10,000) | analytics + evaluation | `scripts/generate_synthetic.py` (seed 42) |
| Ground truth | evaluation ONLY | `ground_truth` table |

**Isolation guarantee:** no engine/service module references `ground_truth`
(static source inspection test: `tests/test_state_and_isolation.py`).

## How ground truth is constructed

Latent qualities (merchant-evidence quality `qm`, claim quality `qc`) drive the
generated evidence; a **type-specific fair-outcome rule** maps the same latent
facts to CARD_MEMBER / MERCHANT / CARD_MEMBER_AFTER_PROOF / HUMAN_REVIEW —
i.e. what a careful human would conclude from those facts.

## Results (latest run, this repo)

| Metric | Value | Notes |
|---|---|---|
| Classification accuracy | **98.9%** | DeterministicClassifier on template descriptions (DEMO mode) |
| Strict decision agreement | **52.4%** | low *by design* — see below |
| Auto-decision count | 1,184 / 10,000 | engine is escalation-first |
| **Auto-decision direction precision** | **97.7%** | when it automates, the direction is right |
| Outcome mix | ~59% escalate · ~30% RME · ~11% auto | honest conservative operation |

### Reading the numbers

The engine is **cost-asymmetric**: denying a genuine victim is treated as the
costlier error, so uncertainty escalates instead of auto-deciding. Strict
agreement therefore understates quality; the safety metric — direction
precision of decisions actually automated — is 97.7%. Production levers that
raise auto-resolution toward the projected 82%: fine-tuned classifier, richer
evidence connectors, network-record access, and threshold tuning per segment.

## Data quality & taxonomy validation

- `validation/data_quality_report.json` — 9 checks: FK integrity, duplicate IDs,
  impossible dates, negative amounts, taxonomy validity, reason-code validity,
  state consistency, evidence references → **9/9 PASS**.
- `validation/taxonomy_validation_report.md` — technical vs supplied mapping:
  common/technical-only/mapping-only codes, one-to-many, many-to-one;
  discrepancies preserved (supplied mapping is authoritative).

## Reproduce

```powershell
python scripts\build_db.py --synthetic 10000
python scripts\validate_data.py
python scripts\run_evaluation.py      # writes evaluation\results.json
pytest tests -q                       # 49 tests
python scripts\run_e2e.py http://127.0.0.1:8000
```
