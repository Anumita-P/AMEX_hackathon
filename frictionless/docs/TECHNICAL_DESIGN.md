# Technical Design

## Layer 1 — Classification

- spaCy: sentence segmentation, entity extraction, normalization
  (regex fallback when the model is not installed — offline guarantee).
- Zero-shot classification into the **internal taxonomy first** (36 types / 6 categories).
  Real mode: BART-large-MNLI entailment scoring against type labels. DEMO mode:
  weighted keyword/phrase + category-cue scoring (transparent and auditable).
- **Dropdown validation**: the cardholder's dropdown is checked against the text;
  mismatches are flagged and the NLP wins.
- Confidence gate: `classification_confidence_gate = 0.65` (config). Below the gate
  the case is marked `requires_human_classification` (per the design doc).
- Output: `{type_code, confidence, ranked, mode}` — never a raw network code.

## Layer 2 — Network mapping

`configuration/network_mapping.yaml` (supplied, **authoritative**) maps
internal type → network reason code(s). One-to-many rows carry a selector
(e.g. FR-01 → 4507 | 4798 selected by `confirmed_fraud`). Known discrepancies
(format variant `QD-1`, retired `FR-07`, unresolved `XX-01`) are preserved and
documented — the runtime normalizes format variants and logs the rest.

## Layers 3–4 — Evidence mapping & collection

`configuration/evidence_rules.yaml` keys required evidence by internal type:
`item, kind (image|document|structured), source, critical`.
Collection matches repository rows to requirements and computes:

```
completeness           = available / required
critical_completeness  = critical_available / critical_required
weighted_completeness  = 0.6·critical + 0.4·overall        (feeds confidence)
```

## Evidence scoring (deterministic anchors)

```
signed delivery confirmation   0.90  STRONG
network/structured records     0.80–0.85
merchant documents             0.65–0.75
merchant email                 0.60  MODERATE
customer statement             0.40
customer screenshot            0.35  WEAK
```
Verification adds +0.05 (below the 0.85 authoritative floor); corroboration
adds up to +0.09. Image evidence strength is derived from vision outputs:

```
damage claim:   strength = 0.18 + 0.40·similarity + 0.35·severity_score·confidence
mismatch claim: strength = 0.18 + 0.40·(1−similarity) + 0.35·label_clarity
```

## Layer 5 — Dispute Integrity (advisory)

Signals (weighted): prior disputes 90d (0.28), merchant dispute rate (0.18),
unusual timing 00–05h (0.17), device/location anomaly (0.22), repeated
cm–merchant disputes (0.15). `suspicion = 0.05 + 0.95·Σ`; flag at ≥ 0.50.
**Hard rule:** a flag can force ESCALATE; it can never produce DENY/REPRESENT.

## Layer 6 — Decision engine

Score ∈ [−1, +1] (+ favours card member). Category weights (from `decision.yaml`):

```
QD: product_condition .30 | merchant_documentation .20 | delivery_proof .10
    return_policy .20 | customer_evidence .20
NR: delivery_proof .35 | merchant_documentation .20 | customer_evidence .25
    transaction_context .20
BA: transaction_pattern .40 | merchant_documentation .20 | network_records .25
    customer_evidence .15
FR: authentication .35 | device_location .30 | spending .15 | merchant_docs .20
SP: service_delivery_proof .35 | merchant_documentation .25 | customer_evidence .20
    communication .20
```

Threshold bands (configurable):

```
score ≥ +0.40            AUTO_APPROVE
+0.20 … +0.40            REQUEST_MORE_EVIDENCE
−0.25 … +0.20            ESCALATE_TO_ANALYST
−0.70 … −0.25            REPRESENT
score ≤ −0.70            AUTO_DENY
```

Additional policies: missing **critical** evidence blocks auto-resolution
(lean ≥ +0.20 → REQUEST_MORE_EVIDENCE, else ESCALATE); integrity flag forces
ESCALATE over any automated outcome.

Confidence model:

```
conf = 0.24·cls_conf(capped .95) + 0.30·weighted_completeness
     + 0.26·min(1, |score|/0.62) + 0.14·(1−suspicion)
× 0.85 if critical evidence missing;  capped 0.62 for RME;  × 0.79 for ESCALATE.
```

## Layer 7 — Reasoning (RAG + constrained NLG)

The rule KB (`configuration/rules_kb.yaml`) supplies citations (AMEX-C32, D11,
D24, C08, F10, S21, FAIR-01/02). The generator is template-grounded: it may only
rephrase emitted facts (dimension, weight, signal, note, burden, rule). No free
LLM generation → no hallucinated facts. The explanation carries a machine-readable
`facts` array that the UI renders as per-evidence contributions.

## Fairness safeguards

1. **Burden of proof** surfaced per case (bearer, obligation, satisfies-with, default).
2. **Demographic blindness** — protected attributes are not decision features.
3. **Merchant history capped** (~10% weight, near-tie breaker only).
4. **Integrity advisory only** — never denies.
5. **Escalation band** — −0.25…+0.20 goes to humans.
6. **Counterfactual check** — re-runs the decision under an attribute swap and
   verifies invariance (`POST /api/cases/{id}/counterfactual`).

## Worked example — Rahul's damaged laptop (D-2026-07821)

```
classify      QD-01 (confidence ≥ .9)           dropdown validated
map           Amex 4553
requirements  6 items; 5 available (merchant QC missing) -> 83% complete
vision        similarity 0.82 ≥ 0.70 -> product verified; damage SEVERE (conf .86)
scoring       damage photo 0.78 STRONG · delivery 0.90 · policy 0.65 · statement 0.45
integrity     suspicion 0.09 -> no flag
decision      +0.41 (product .30·+0.76, docs .20·−0.45, delivery .10·+0.20,
              policy .20·+0.60, customer .20·+0.60)
action        AUTO-APPROVE · confidence 81% · refund ₹75,000
rule          AMEX-C32 — burden on merchant (no pre-shipment QC produced)
```
