# Reason Code Correction Spec

**Applied on branch `sayantika/evidence-reading-deadlines-reason-codes`.**
This is the working document the correction in `configuration/network_mapping.yaml`
and `configuration/rules_kb.yaml` was applied from. Kept in the repo because both
config files cite it, and because the audit trail matters more than the diff.

## Sources of truth — two, and they agree with each other

1. **`Dispute codes.xlsx`** (sheet *Amex Code mapping*) — the Amex-supplied
   workbook the taxonomy was built from. **Primary evidence.**
2. **American Express — *Chargeback Codes: What They Mean*** (AU market, 34 pp).
   Matches the workbook word-for-word on 4507, 4521, 4553 and 4554.

Both disagreed with the shipped `network_mapping.yaml` in the same places. The
gap was between the shipped config and the supplied workbook — not between the
team and Amex.

## The numeric codes were CORRECT

Amex publishes two current code systems: **AU numeric** (4553, 4554, 4521) and
**US alphanumeric** (C32, F24, P08). Using numeric codes is not a mistake — they
are correct for the AU market. The mistakes were the *labels attached to them*,
three *invented* codes, and eleven real codes left unused.

This deployment standardises on **AU numeric**, and `rules_kb.yaml` has been
aligned to it (it previously used US alphanumeric ids, mixing two regions in one
system).

## What was wrong

| Code | Amex's actual description | Shipped label | Verdict |
|---|---|---|---|
| 4507 | Incorrect Transaction Amount Or PAN Presented | "Fraud - Card Member Denies Transaction" | mislabelled |
| 4512 | Multiple Processing | "Fraud - Counterfeit Card" | mislabelled |
| 4513 | Credit Not Presented | "Fraud - Card Not Received" | mislabelled |
| 4515 | Paid Through Other Means | "Fraud - Card Present" | mislabelled |
| 4517 | Request For Support Illegible / Incomplete | "Fraud - No Card Member Authorization" | mislabelled |
| 4521 | Invalid Authorisation | "No Card Member Authorization" | mislabelled |
| 4530 | Currency Discrepancy | "Card Member Does Not Recognize Transaction" | mislabelled |
| 4534 | Multiple ROCs (fraud denial) | "Duplicate Processing" | swapped with 4512 |
| **4541** | **does not exist** | "Incorrect Amount" | fabricated |
| **4555** | **does not exist** | "Not Otherwise Classified" — *and it was `default_reason_code`* | fabricated |
| **4557** | **does not exist** | "Credit Not Processed" | fabricated |

Five codes were labelled "Fraud" and none of the five is a fraud code.

## Scale

| | |
|---|---|
| Mappings changed | **26 of 36** |
| Codes mislabelled | 8 |
| Codes that do not exist | 3 |
| Distinct codes emitted: before → after | 14 → **16** |
| Types mapped to `4553`: before → after | **17 → 8** |

`4553` had been absorbing damaged goods, wrong items, never-arrived parcels and
unrendered services alike. It now means what Amex says it means.

## Replacements for the fabricated codes

| Removed | Replaced with |
|---|---|
| `4541` | **`4507`** Incorrect Transaction Amount Or PAN Presented |
| `4555` | **`4754`** Local Regulatory / Legal Dispute (now the default) |
| `4557` | **`4513`** Credit Not Presented |

## The corrected mapping

See `configuration/network_mapping.yaml`; every changed row carries an inline
comment recording its previous value. Highlights:

* **All five NR types → `4554`** "Goods And Services Not Received" (was `4553`).
  Non-receipt filed under a quality code is the kind of mismatch an issuer
  bounces.
* **`QD-05` missing parts → `4554`** — missing parts is *partial receipt*, which
  4554 names explicitly, not a description dispute.
* **`SP-01/02/03/05` → `4554`** — 4554 reads "goods and or services" throughout.
* **`BA-01` → `4512`**, **`FR-06` → `4534`** — the two were swapped.
* **`QD-08` and `FR-04`** were unmapped and fell through to the fabricated
  default; both now map to real codes.

## Region unified in `rules_kb.yaml`

| Old id | New id | Reason code |
|---|---|---|
| `AMEX-C32` | `AMEX-4553-R2` | 4553 Reason 2 — damaged / defective |
| `AMEX-C33` | `AMEX-4553-R1` | 4553 Reason 1 — not as described |
| `AMEX-D11` | `AMEX-4554` | 4554 — not received |
| `AMEX-D24` | `AMEX-4512` | 4512 — multiple processing |
| `AMEX-C08` | `AMEX-4513` | 4513 — credit not presented |
| `AMEX-F10` | `AMEX-4540` / `AMEX-4521` | split: fraud vs authorisation |
| `AMEX-S21` | `AMEX-4554` | services not rendered |

`AMEX-F10` had been serving both fraud and authorisation disputes. They are
different rules and now have different ids.

US alphanumeric equivalents, if this deployment ever targets that market:
`4553 R1 → C31 · 4553 R2 → C32 · 4554 → C08 · 4512 → P08 · 4513 → C02 ·
4540 → F29 · 4521 → A01/A02`.

## Two taxonomies, both 36 types — but not the same 36

| Family | `Dispute codes.xlsx` | `configuration/taxonomy.yaml` |
|---|---|---|
| FR — Fraud | *(none)* | **FR-01..FR-06** (6) |
| NR — Non-receipt | NR-01..NR-05 (5) | NR-01..NR-05 (5) |
| QD — Quality/description | QD-01..QD-06 (6) | QD-01..**QD-08** (8) |
| BA — Billing/amount | BA-01..**BA-08** (8) | BA-01..BA-07 (7) |
| **CR — Cancellation/return/recurring** | **CR-01..CR-06 (6)** | ***(none)*** |
| AR — Authorization/recognition | AR-01..AR-03 (3) | AR-01..**AR-05** (5) |
| SP — Special/industry | SP-01..**SP-08** (8) | SP-01..SP-05 (5) |
| **Total** | **36** | **36** |

**Deliberately NOT reconciled.** The CR family — returns without refund,
cancelled-but-still-charged, cancelled subscriptions, free-trial auto-conversion,
hotel no-show, goods refused at delivery — has no classifier target in the
running system. The FR family has no row in the supplied workbook, which is why
the old config invented fraud labels for 4507/4512/4513/4515/4517: it needed
codes for a family the workbook never defined.

This is also the true origin of the orphans the validation report flags as
"supplied discrepancies" — `FR-07`, `QD-1` and `XX-01` are artefacts of mapping
one scheme onto another, not of anything Amex published. They have been removed
from the config; `_normalize_code` still handles format variants at runtime.

Present this divergence as a finding rather than silently reconciling it.

## Codes to EMIT, not classify

Four codes describe an *outcome of the dispute process*, not a complaint. They
are declared under `process_outcome_codes` in the mapping and should be produced
by the decision engine, never predicted by the classifier.

| Code | Emit when |
|---|---|
| `4516` Request For Support Not Fulfilled | merchant did not respond within the window |
| `4517` Request For Support Illegible / Incomplete | merchant responded but `missing_critical` is non-empty |
| `4536` Late Presentment | charge submitted outside the agreed window |
| `4523` Unassigned Card Member Account Number | submission validation failure |

Both conditions behind 4516/4517 are already computed by the evidence gate.

## Future work this unlocks

**Evidence requirements, published per code.** Every AU code carries a
*"Requirements to challenge a dispute"* list — the exact content
`evidence_rules.yaml` encodes by hand, and directly machine-encodable:

* **4553** — proof the merchant attempted repair or replacement; proof the card
  member agreed to accept the goods "as is"; the return policy supplied at
  purchase.
* **4554** — proof of delivery to the specified address; for digital goods, IP
  match, email match, or post-transaction access; customs seizure evidence.
* **4540** — a full Compelling Evidence ladder: device id, IP + geolocation,
  AAV/CSC responses of "Y", prior undisputed transactions, CDCVM capture.

**A missing pipeline stage.** Six Retrieval Request codes (`6003`, `6006`,
`6008`, `6013`, `6014`, `6016`) precede a chargeback: Amex asks for documents
first, and failure to respond in time may itself cause a chargeback. This
pipeline begins *after* that stage — yet it is exactly where an
evidence-completeness engine is most valuable.

**Deadlines to encode.** Every AU code carries the same two: a **120-day** card
member dispute window from the date Amex processed the transaction, and a
**20-day** merchant challenge window from the date of chargeback. Two documented
exceptions: **4554** runs its 120 days from the date delivery was *expected*
(capped at 540 days from processing); **4513** runs from the date of
cancellation, return, or written credit acknowledgement.

## Validation

Enforced by `tests/test_taxonomy_mapping.py`, which now checks the mapping
against the guide rather than asserting the config back to itself:

- [x] Every emitted code is declared in the network block
- [x] No `4541`, `4555`, `4557` anywhere
- [x] All five `NR-*` types map to `4554`
- [x] `BA-01` → `4512`, `FR-06` → `4534` (not swapped)
- [x] `QD-05` → `4554` (partial receipt)
- [x] `SP-01/02/03/05` → `4554`
- [x] No more than 8 types map to `4553`
- [x] `QD-1`, `FR-07`, `XX-01` removed
- [x] All 36 taxonomy types mapped — none falls through to the default
- [x] `rules_kb.yaml` and `network_mapping.yaml` use the same region
- [x] `pytest tests -q` green
