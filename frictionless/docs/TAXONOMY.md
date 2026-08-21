# Taxonomy & Network Mapping

## Two separate concepts (never conflated)

1. **Internal Dispute Taxonomy** — our normalized 36-type classification
   (6 categories). What Layer 1 outputs.
2. **Network Reason Codes** — network-specific codes (here: Amex). Resolved
   later by Layer 2 from the supplied mapping. We never classify free text
   directly into a raw reason code.

```
user description -> NLP classification -> Internal Dispute Type
   -> network mapping -> Network Reason Code
   -> network-specific evidence rules -> decision engine
```

## The 36 internal types

| Cat | Codes | Category |
|---|---|---|
| FR | FR-01…FR-06 | Fraud & Unauthorized Use |
| NR | NR-01…NR-05 | Non-Receipt of Goods |
| QD | QD-01…QD-08 | Quality & Description |
| BA | BA-01…BA-07 | Billing & Processing Anomalies |
| AR | AR-01…AR-05 | Authorization & Recurring |
| SP | SP-01…SP-05 | Service & Subscription |

Full labels + classification keywords: `configuration/taxonomy.yaml`
(also served at `GET /api/taxonomy`).

## Amex reason codes used (simplified demo labels)

4507, 4512, 4513, 4515, 4517, 4521, 4530, 4534, 4541, 4544, 4553, 4555,
4557, 4798 — see `GET /api/network-codes`. Labels are simplified for the
prototype; consult official Amex documentation for production semantics.

## Supplied mapping policy

`configuration/network_mapping.yaml` is **authoritative** for network-code
mapping and is preserved verbatim, including known discrepancies:

| Code | Status | Runtime behaviour |
|---|---|---|
| `QD-1` | format variant of QD-01 | normalized to QD-01, event logged |
| `FR-07` | retired in final taxonomy | preserved; never selected |
| `XX-01` | unresolved | falls back to default 4555, logged |
| `QD-08` | technical-only (no supplied mapping) | default 4555, logged |
| `FR-01` | one-to-many (4507 / 4798) | selector: `confirmed_fraud` |
| `4553` etc. | many-to-one | documented in validation report |

The validation report (`validation/taxonomy_validation_report.md`, also served
at `GET /api/validation/taxonomy-report`) lists common / technical-only /
mapping-only codes, one-to-many and many-to-one mappings.

## Evidence rules are keyed by internal type

`configuration/evidence_rules.yaml` (Layer 2b). Adding a new dispute type or
changing evidence requirements is a config edit — no code change.
