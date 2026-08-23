# Handover — grounding, RAG, vision, documents, deployment

Written 22 August 2026. Everything below is on `soham/grounding`; **main is untouched.**

---

## 1. Run it

```bash
# environment (Python 3.11 via uv — .venv is 3.9 and cannot boot the app)
export PATH="$HOME/.local/bin:$PATH"
uv venv .venv311 --python 3.11
uv pip install --python .venv311/bin/python fastapi uvicorn pyyaml cryptography \
  pytest httpx spacy torch transformers pypdf rank_bm25 huggingface_hub \
  joblib scikit-learn rapidocr-onnxruntime pillow numpy prometheus_client

# artefacts (git-ignored build outputs: weights, corpus, index, database)
./.venv311/bin/python scripts/prepare_models.py

# run — STRICT so it refuses to start rather than silently use stand-ins
cd backend && AI_MODE=strict ../../.venv311/bin/python -m uvicorn app.main:app \
  --host 127.0.0.1 --port 8000
```

Logins: `rahul@example.com` (card member), `electromart@example.com` (merchant),
`analyst@example.com` (analyst) — all `Frictionless#2026`.

Node is not installed system-wide; a portable v22 sits at
`/tmp/node-v22.14.0-darwin-arm64/bin` for `npm run build`.

---

## 2. What the numbers are

| | before | after |
|---|---|---|
| Classification, unseen wording | 15/18 category | **18/18** |
| Cases below the confidence gate | 8 of 8 | **1 of 8** |
| Damage detection | BLIP: 0.34 on a cracked screen | **0.9655** binary |
| Damage severity | — | **0.8561** (4-class) |
| Calibration (Brier) | 0.1030 | **0.0252** |
| Documents read | 0 | 9, cross-checked against the record |
| Rule citations | 6-line hard-coded dict | **494 passages**, version-hashed |
| Ground-truth outcomes | — | **8/8** |
| Tests | 44 | **101** |

Per product (severity): phone 0.991 · laptop 0.933 · luggage 0.837 · mixed 0.751 ·
shoe 0.687. **Never quote the aggregate** — it hides that shoe is weak and that shoe
binary at 1.000 is probably a shortcut (intact footwear is catalogue photography,
damaged footwear is macro imagery, so the model may be separating photo *style*).

---

## 3. The findings that cost the most to establish

**The demo flattered the system.** With real models loaded, one in four
quality-of-goods cases misrouted and every case fell below the confidence gate. The
published results held in DEMO mode only. Found by building
`scripts/baseline_compare.py` and running both modes; nobody had compared them.

**CLIP cannot establish product identity.** A *different* headphone model scored
0.713 against its listing; the *genuine* laptop scored 0.693. No threshold separates
them — CLIP encodes category, not instance. Identity now comes from the SKU record
(`SMS-PRO-ANC` vs `SMS-LT-BLK`), which is exact and auditable. **Do not try to tune
this.**

**A reference corpus with no negatives is not a classifier.** Our AI-generated
library scored 63.9% on 638 real photographs — precisely the base rate — because all
twelve categories were problem categories. It could only vote "damaged".

**Removing non-commercially-licensed data made the model better.** Dropping MVTec AD
lifted binary accuracy 0.8777 → 0.9045 and halved the Brier score. Industrial wood
and transistor imagery is off-domain for consumer disputes.

**We were tuning on the wrong distribution.** Models trained on real photographs
score *worse* on this repo's AI-generated demo assets. That is a domain gap, not
evidence that zero-shot is better. Real customers submit real photographs.

**OCR fails silently.** At heavy degradation, extraction returned a value *every
time* and was wrong more than half. Confidence separates the regimes without overlap,
so verification abstains below 0.93 and asks for a clearer photograph.

**The rulebook already contains the evidence matrix.** The Merchant Regulations
specify, per reason code, "Information provided with the Chargeback" (the card
member's burden) and "Support required to request a Chargeback Reversal" (the
merchant's). `evidence_rules.yaml` was a hand-typed guess at something Amex
publishes.

**Five reason codes in our config are wrong.** `C08` is goods-not-received, not
credit-not-processed (that is `C02`); `C33` should be `C31`; `F10` is "missing
imprint". Awaiting mentor confirmation before correcting.

---

## 4. Architecture, by stage

| stage | what changed |
|---|---|
| 01 Classification | `deberta-v3-large-zeroshot`, prompt framed as a *complaint*, confidence as a top-vs-runner-up margin, gate calibrated per backend from measured accuracy |
| 03 Requirements | evidence **roles** (what question an item answers) + alias families; a within-category retype no longer fabricates a missing item |
| 05 Image | Stage A category only · **Stage A2 relevance gate** · Stage B trained head · reference matches (advisory) |
| 05b Evidence quality | **new SSE stage** — unusable photos reported immediately, not at stage 10 |
| 05e Documents | **new** — PDF/SVG/OCR, cross-checked against the transaction record, ±0.08 reliability |
| 08 Decision | unchanged and deliberately so. Confidence decides *whether*; facts decide *how much*. The score never multiplies the refund |
| 09 Explanation | real retrieval over 494 passages, quoted with section, page, URL, sha256, filtered to the edition in force **on the transaction date** |

Cross-cutting: background resolution on filing (`services/jobs.py`), notifications
to all three roles (`services/notifications.py`), SMTP with a local outbox
(`services/mailer.py`), Prometheus metrics matching Sayantika's dashboards
(`observability/metrics.py`), strict mode and preflight (`startup.py`).

---

## 5. Deliberate design choices, and why

**Frozen encoder + fitted linear head, not fine-tuning.** A fine-tuned network
outputs 0.83 and cannot say why. A head over a fixed encoder stays traceable,
retrains in seconds, and yields calibrated frequencies rather than a softmax over
prompts someone wrote.

**Retrieval derives config; humans promote it.** Evidence requirements decide whether
a case can auto-resolve, so they must not shift because a parser behaved differently
on a re-run. `evidence_rules_derived.yaml` is `status: staging`.

**Reference images are advisory and can never move the score.** Marked
`influences_decision: false` in code so nobody wires it in by accident.

**Gates remove questions rather than tune answers.** A severity model asked about a
barcode answers 0.713 because it must answer something. So it is not asked.

**Threads, not a task queue.** `/api/ops/queue` reports `durable: false` and says
in-flight jobs are lost on restart. The interface is queue-shaped so Celery swaps in
later.

**Email is best-effort over a local outbox.** Storage is the source of truth: a demo
should not depend on venue wifi, and a mail outage must never fail a dispute.

---

## 6. Self-service filing (the customer can now start a dispute)

Intake used to be analyst-only: the role the product exists for was the one role
that could not start anything. `POST /api/disputes` had accepted card-member
filing for a while, but nothing on screen used it.

- **`/cardmember/new`** — pick the charge, describe what happened, file.
- **The engine starts on submit** and the page does not navigate away, so the
  customer watches all twelve stages run with nobody having picked the case up.
- **`EvidenceRequest`** shows what each party still owes *and the question each
  item answers*, with upload; a new upload re-runs the engine.
- **`NotificationBell`** in the nav for every role, scoped in SQL server-side.

Three things had to be fixed for a self-filed case to be decidable at all, each
measured rather than assumed:

| problem | effect | fix |
|---|---|---|
| the description was never stored as `customer_statement` | that item is a *critical* default, so the engine asked the customer for the statement they had just written, and refused to decide until they repeated it | filing writes the statement as evidence |
| free-text intake minted a product with `reference_description = "synthetic intake"` | CLIP compared the damage photo against that literal string — similarity 0.056, `product_condition` (weight 0.30) contributed +0.03 | file against a **real transaction**, inheriting the merchant's SKU, listing image and reference description → +0.18 |
| delivery and policy records existed in `shipments`/`policies` but never became evidence | the decision read "no delivery record" and "no return policy on file" for a transaction whose records sat in the same database | filing materialises held records as evidence, each marked with its provenance |

Measured on a self-filed damage claim, end to end: **score 0.08 → 0.339,
confidence 0.34 → 0.62, ESCALATE → REQUEST_MORE_EVIDENCE**, 7 evidence items.
Curated ground truth stayed at **8/8** and the suite at **101 passed**.

`scripts/seed_purchases.py` gives every demo card member undisputed charges to
file against; `scripts/resolve_seeded.py` resolves seeded cases so the analyst
opens onto reasoned work rather than raw complaints. Both run from `build_db.py`.

---

## 6c. Resolution is two phases, not one

Filing used to run the whole pipeline. That meant the engine scored a case
before either party had been asked for anything — no photograph from the card
member, no QC record or delivery proof from the merchant — and did the only
honest thing available to it: escalate for want of evidence. Every single time.
That is a formality wearing the costume of automation.

```
FILE ──▶ INTAKE (stages 01–04)                  ──▶ AWAITING_EVIDENCE
         classify · reason code · requirements       both parties told what
         · what is already on file                   they owe, and by when
                                                          │
                          ┌───────────────────────────────┴──────────────┐
                          │ both supplied, OR both windows closed        │
                          ▼                                              │
         ASSESSMENT (stages 05–12) ──▶ DECIDED         reminders every 6h┘
         images · documents · scoring · integrity
         · decision · explanation · action
```

**Two clocks, and they are different in kind.**

| party | window | where it comes from |
|---|---|---|
| card member | **24 hours** | Our service policy. Labelled as such everywhere it appears, with no citation, because condition evidence decays — packaging is discarded, damaged goods go back — and inventing a regulation to justify a product decision would be worse than the decision. |
| merchant | **retrieved per dispute** | `engines/deadlines.py` queries the rule index. Amex Merchant Regulations **§5.5a** is twenty days; **§5.5c** cuts it to **ten for India**, §5.5b to five for Argentina, §5.5d to five for certain EEA/UK claims. The clause is parsed per lettered sub-item and carried with the number, so every deadline shown traces to the sentence that set it. |

Hard-coding twenty days — which the code did in two places — was wrong by a
factor of two for this deployment, and wrong in the direction that costs the
card member their money.

**What moves a case forward:** every upload and every merchant response calls
`intake.advance`; a deadline sweep (`jobs.start_sweeper`, 60s) catches the case
where nobody does anything, because silence must not let a party freeze a
dispute. Reminders name the missing items and the time left, rate-limited to one
per party per 6 hours. An analyst may force assessment early; no one else can,
since that would deny the other side the window the regulations give them.

**Two defects found while building it:**

- `actions.recalculate` reads `ai_analysis_json` off the evidence rows and never
  runs vision or the document reader. It was what a merchant response triggered,
  so a case assessed that way was decided **without anyone looking at the card
  member's photograph** — measured at score 0.129 versus 0.339 for the same case
  through the real pipeline. First assessment now runs the pipeline; `recalculate`
  is kept only for re-deciding a case whose images have already been analysed.
- `mailer.send` blocked on SMTP inside the pipeline. Two notifications at the end
  of intake sat on a 10-second timeout each, so **every filing stalled for twenty
  seconds** while the customer watched a spinner. Delivery is now on a thread;
  the outbox is still written synchronously. The test suite went from 135s to 4s.

108 tests pass; curated ground truth is unchanged at **8/8**.

---

## 6e. A dispute about something the system has never seen

Filing against a seeded charge worked. Filing against a shop the customer typed
in did not, and the failure was invisible from the card member's side: intake
minted a merchant row with a fresh id, **no account existed for it**, so nobody
could sign in as that merchant, so the evidence they owed could never arrive, so
the case sat in `AWAITING_EVIDENCE` until its deadline expired. The customer was
told "the merchant has been asked for a QC record" about a merchant with no way
in. The analyst got an alert about a case their dashboard did not list.

Three changes make free-text filing behave like the seeded path:

1. **Merchant logins are derived from the merchants table** rather than the fixed
   `DEMO_ACCOUNTS` list (`services/auth.py`). Any row in `merchants` can be
   signed into with the demo password, so "every merchant in the database can log
   in" is true by construction and survives a restart.
2. **A typed name reuses the existing shop.** "electro mart" attaches to M-2001
   rather than minting a second, unrelated ElectroMart that the real one never
   hears about. Compared on letters and digits only.
3. **The filing confirmation says who was notified and how to answer as them** —
   one person plays all three parts in a demo, and a dispute filed against
   SoundMax is invisible to ElectroMart no matter how many times you reload.
   Suppressed unless `DEMO_HANDOFF=1`.

Verified end to end: free-text dispute → merchant "Vivo India Store" created →
`vivoindiastore@example.com` signs in, sees the case and what it owes with a
10-day window → both sides upload → assessment runs → analyst sees it in the
live queue with a clickable alert.

---

## 6f. Stage A, and what a caption template is worth

CLIP's text encoder was trained on natural captions, so a bare catalogue name is
out of distribution:

```
"Vivo V29 5G smartphone"                     i2t 0.151   below threshold
"a photograph of a Vivo V29 5G smartphone"   i2t 0.161
"a smartphone with a glass touchscreen"      i2t 0.215
```

A photograph that plainly shows a cracked phone was scored as inconsistent with
"Vivo V29 5G smartphone" because model numbers and marketing tokens dilute the
embedding — and free-text disputes always carry bare product names, so this hit
exactly the path a customer types by hand. `PRODUCT_CAPTION` now wraps the
description, the same trick the classifier (hypothesis template) and the
relevance gate (natural prompts) already use.

It is an improvement, not a fix: on a mixed set of real photos against real
product names, **no threshold separates cleanly**. That matches the 840-image
evaluation, where correct pairings (0.124–0.308) overlap wrong ones
(−0.014–0.225). The known fix is a softmax over candidates drawn from the
merchant's catalogue — measured at 96.7% argmax accuracy versus 92.9% balanced
for the threshold — and it needs catalogue plumbing, not a better word list. A
generic contrast set fails on the cases that matter: with "headphones, earphones
or audio equipment" in it a genuine headphones photo scored 0.005 and was
rejected; without electronics in it a cracked phone scored 0.740 for headphones
and was accepted.

**The threshold was then set from a sweep on those 840 photographs, not by eye:**

| cut | true accept | false accept | balanced |
|---|---|---|---|
| 0.15 | 98.7% | 19.8% | 84.9% |
| 0.17 | 94.8% | 8.3% | 92.5% |
| **0.18** | **90.6%** | **4.6%** | **94.2%** |
| 0.19 | 86.5% | 2.4% | 94.8% |

The two errors do not cost the same, and not in the direction that first looks
obvious. A **false reject** drops `product_condition` from ~+0.79 to +0.10, which
pushes the case out of the auto-decide bands into ESCALATE — a human then looks
at the photograph. A **false accept** lets a photograph of something else count
as the transacted product, and that path can reach AUTO_APPROVE, where money
moves with no human in the loop. Escalation is a safety net for the first error;
there is no net for the second. So the cut sits above the balanced midpoint at
**0.18**, roughly halving false accepts for four points of true accept.

---

## 6g. The score must measure what the parties were asked for

A merchant uploaded every document the case requested and the decision read
**"merchant documentation 0/1 provided"**. Two independent lists, no coupling:

| | decided | where |
|---|---|---|
| what to ASK the merchant for | `evidence_rules.yaml` per internal type | QD-04 → `merchant_qc_record`, `warranty_terms` |
| what to COUNT in the score | `ctx["merchant_doc_items"]`, hard-coded at intake | `["merchant_packaging_qc"]` for every QD |

QD-04 never mentions packaging QC. So the merchant discharged their burden in
full and the engine scored them at zero, and the customer watched the case
escalate for want of documents that had already arrived. Worse, intake wrote
that constant from a *quick classification hint*, before the real classifier had
run — it could not have been right except by accident.

`decision.merchant_doc_items()` now derives the list from the same requirements
the parties were shown, excluding items another dimension already scores so
nothing is double-counted. `ctx` still wins when set, because the curated cases
pin it and their ground truth was established against it.

**And the sign was backwards.** `_qd_merchant_docs` computed
`-0.80 + 0.70 * ratio`, so a merchant who produced **nothing** scored −0.80,
strongly in their own favour. That contradicts two things the system already
says aloud:

- `burden.py` for this very category: *"Merchant — show the item was undamaged
  at the time of shipment. If not met: outcome leans toward the card member."*
  The explanation shown to the customer said one thing while the arithmetic
  underneath did the opposite.
- `_nr_delivery_proof`, the sibling function for the identical burden structure,
  returns **+0.9** with *"merchant provided no delivery evidence — burden of
  proof not discharged"*.

Now `0.80 − 1.50 * ratio`: nothing produced leans to the card member, a complete
answer leans to the merchant. Ground truth **held at 8/8**; D-2026-07881 moved
REQUEST_MORE_EVIDENCE → ESCALATE, which is *closer* to its `HUMAN_REVIEW` label.

Verified on the reported case: QD-04, merchant asked for `merchant_qc_record` and
`warranty_terms`, uploaded both → **"merchant documentation 2/2 provided"**,
signal −0.70.

**And the weights covered evidence the dispute never asks for.** QD-04 requires
a customer photo, a QC record and warranty terms — nothing else. The QD weight
table also carries `delivery_proof` (0.10) and `return_policy` (0.20), so a
QD-04 case was permanently docked for a delivery record and a returns policy no
party had been asked to produce: **30% of the weight spent on evidence that
could never arrive.** `_applicable_weights` now drops dimensions with no
corresponding requirement and renormalises the rest to 1.0, so a score means the
same thing whatever the dispute type.

The reported case, end to end after all three fixes:

```
QD-04   card member asked for: customer_photo
        merchant asked for:    merchant_qc_record, warranty_terms  (both uploaded)

merchant_documentation  w 0.29  -0.70   merchant documentation 2/2 provided
product_condition       w 0.43  +0.36   damage confirmed, but no reference image
                                        exists so it cannot be tied to the product
customer_evidence       w 0.29  +0.23   customer evidence assessed
                                        -> ESCALATE_TO_ANALYST, score +0.019
```

Every line is now something a party was actually asked for. Ground truth held at
**8/8** through all three changes.

---

## 6i. Stage A abstains rather than guessing

The same case exposed a false reject. A photograph that plainly showed a cracked
phone was scored "not consistent with the transacted product category", because
free-text intake supplies whatever the customer typed and brand tokens dilute
the embedding:

```
"smartphone"               0.210   accepted
"Vivo V29 5G smartphone"   0.173   rejected
```

0.037 on wording alone — wider than the whole margin between the correct and
wrong distributions. Thresholding that is a coin flip dressed as a measurement.

Two changes: **prompt ensembling** over six templates (what the CLIP paper does
for zero-shot; lifts the correct floor 0.118 → 0.133 on the 840-image corpus,
threshold re-swept to 0.19 at 91.4% true / 5.1% false accept), and **abstention**
— with no reference image there is no reliable description, so `category_consistent`
returns `None` and `_qd_product_condition` treats unknown differently from
inconsistent. Charging the card member for the system's own missing reference
data was the bug.

---

## 6h. Evidence surfaces: one, not three

The merchant response panel carried two controls that could not work:

- a **checkbox list of six fixed items** which attached a canned demo document
  rather than anything the merchant owned, and had no relationship to what the
  pipeline had asked for;
- a **file picker hard-wired to `item: "uploaded_receipt"`** — a real encrypted
  upload that satisfied no requirement, because nothing ever asks for that item.

Both removed. Evidence now goes through `EvidenceRequest`, which lists the items
*this* dispute type requires and uploads against them — and which both parties
get. There was never a rule saying only merchants could attach evidence; it was
an asymmetry in the old UI.

---

## 6d. Scoring: what the weights actually do

`configuration/decision.yaml` → `weights:` holds the per-category dimension
weights. They are dispute-type dynamic at the **category** level (QD/NR/BA/FR/
AR/SP), not the type level — QD-01 (damaged) and QD-03 (wrong item) share one
table although the decisive evidence differs.

The pipeline is three layers, and only the first is measured:

| layer | where | how the numbers were set |
|---|---|---|
| per-item strength | `engines/scoring.py` `BASE_RELIABILITY` | 35 hand-set priors by evidence type, ± verification and document corroboration |
| per-dimension signal | `engines/decision.py` `_qd_*`, `_nr_*`, … | hand-written functions returning −1..+1 |
| weighted sum | `configuration/decision.yaml` `weights` | expert judgement, checked against 8 curated cases |

**`scripts/audit_weights.py` measures nominal weight against reachable range.**
A dimension weighted 0.30 only carries 30% of the decision if its signal can
actually span −1..+1. Most cannot:

```
QD/product_condition    0.30   -0.35..+0.85   60%   effective 0.180
QD/delivery_proof       0.10   -0.20..+0.20   20%   effective 0.020
QD/customer_evidence    0.20   +0.05..+0.55   25%   effective 0.050
NR/delivery_proof       0.35   -1.00..+0.90   95%   effective 0.332
SP/merchant_docs        0.25   +0.10..+0.30   10%   effective 0.025
```

Some of that is deliberate — delivery proof genuinely says little about whether
an item arrived broken — but the config does not say so, so the weight table
reads as a claim the engine does not honour. **Fixing the magnitudes needs
outcome data the project does not have.** Do not retune them by opinion; that
swaps one set of unmeasured constants for another.

**One structural defect, found and fixed.** `weights.AR` carried
`network_records: 0.15` for a dimension the AR branch never computed, so `run()`
substituted a constant 0.0 and **15% of every authorisation decision was dead
weight** — while `device_location_context`, which the branch *did* compute, had
no weight and was discarded. AR now computes `network_records` (authorisation
and settlement records, which is what an AR dispute turns on) and drops the
device/location signal, which is a fraud question. `tests/test_decision.py` pins
dispatch keys to weight keys for every category so it cannot recur.

Note the curated set contains **no AR case at all**, which is why 8/8 never
caught it.

---

## 6b. Flagged, deliberately not changed

`decision._qd_merchant_docs` computes `s = -0.80 + 0.70 * ratio`. On the score
scale (−1 favours merchant, +1 favours card member) that means a merchant who
supplies **nothing** scores −0.80 — strongly in their own favour — and supplying
everything moves the score *toward the customer* (−0.10). The sibling function
`_nr_delivery_proof` treats the same situation the opposite way, returning
**+0.9** with the note "burden of proof not discharged".

It looks inverted. It was left alone because the curated set scores **8/8**
against ground truth as it stands, the weight is only 0.20, and re-signing it
would shift every QD score by up to 0.18. Worth a decision from whoever owns
`decision.py` — same bucket as the reason-code corrections.

---

## 7. Open work

1. **Analyst dashboard rebuilt** around pre-reasoned cases instead of a "run" button. The button is now labelled "Replay the reasoning", but the dashboard itself is unchanged.
2. **Rule-refresh endpoint** — staging/promotion machinery exists, has no route.
3. **Docker never built** — written, unverified, no Docker on the dev machine.
4. **Derived evidence rules** — 14 codes staged, awaiting review.
5. **Reason-code corrections** — awaiting mentor confirmation.
6. **`_qd_merchant_docs` sign** — see 6b.
7. **Branch reconciliation** — see below.

---

## 8. The coordination problem

Three people built grounding + RAG independently. Sayantika's
`grounding-rag-observability` overlaps this branch on **14 core files** and cannot be
merged cleanly — they are two implementations of the same subsystems. Her `ops/`
directory was pulled in (that alone); the rest is unresolved.

The same duplication happened four times: grounding, RAG, the rule corpus, and
Docker/compose. Before building anything, check whether a teammate already has it.

---

## 9. Scripts worth knowing

| script | what it does |
|---|---|
| `prepare_models.py` | builds/verifies every artefact; `--check` for a health probe |
| `baseline_compare.py` | runs all curated cases in one mode, scores against **ground truth**, diffs two runs |
| `bench_classifier.py` | scores any zero-shot checkpoint on tune + held-out sets |
| `fetch_rules.py` / `build_rule_index.py` | rule corpus and hybrid index |
| `derive_evidence_rules.py` | extracts the evidence matrix from the rulebook |
| `build_unified_damage_model.py` | trains the damage head across all corpora |
| `ocr_pressure_test.py` | document extraction vs photograph degradation |
| `experiment_real_transfer.py` | does synthetic reference data transfer to real photos |
| `seed_purchases.py` | undisputed charges (with delivery + policy records) to file against |
| `resolve_seeded.py` | resolves seeded cases so the analyst opens onto reasoned work |
| `baseline_compare.py run --mode real` | the 8/8 ground-truth check to run after touching decision or evidence code |
| `verify_models.py` | 22 checks that every stage is a real model; fails loudly on a stand-in |
| `audit_weights.py` | nominal vs reachable dimension weight, per category |
| `eval_stage_a.py` | Stage A category matching on the real labelled corpus |

Visual reports live in `docs/*.html` — `product_architecture.html` is the interactive
drill-down; `status.html` is the summary.
