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

---

# Addendum — evidence acceptance, clocks, and outcomes on expiry

Written 23 August 2026, continuing on `soham/grounding`.

## 1. Three bugs, one reported symptom

A merchant uploaded a genuine QC record, was told *"more evidence required"*
without being told **what**, re-uploaded the same file, and was told it *"does
not read as any recognised document type"*. Three separate defects.

**The reader was fine; the typer was a keyword table.** RapidOCR read the page
at 0.977 confidence and returned the title as out-of-order fragments -
`'CONTROL'`, `'QUALITY C'`, `'MERCHANT'`. `fields.DOC_TYPES` asked whether the
literal phrase `"quality control"` appeared in the joined text. It did not, so
`doc_type=None` and the file was refused. Documents are now read and typed by a
vision model; the phrase table remains as the offline fallback.

**The gate counted presence; the decision engine counted validity.** They never
spoke. `evidence_engine.collect` matched requirements by item *name*, so a file
the document engine had already thrown out still satisfied its requirement -
readiness reported *"evidence complete on both sides"* while the decision
engine, which does read the verdict, scored the same case as *"merchant
documentation 1/2 provided"* and asked for more evidence. Nothing was
outstanding as far as the gate knew, so the request could name nothing.
`collect` now consults the verdict, and a rejected item goes back on the
outstanding list **carrying the reader's sentence**.

**Nothing told the sender what was wrong.** Reminders repeated the item name to
someone who believed they had already supplied it. They now quote the rejection.

## 2. Clocks start on events, not on filing

Both windows ran from `filed_at`, which is wrong twice over.

| clock | starts when | why not filing |
|---|---|---|
| card member | the evidence request is issued | between filing and the request the pipeline is still classifying; charging that to the customer shows them a window they never had |
| merchant | the card member's evidence is complete | it was ticking while the case waited on the customer, so a slow customer silently ate the merchant's window |

Anchors live in `ctx_json.clocks` (`services/clocks.py`), stamped **once** - a
second upload must not restart a window that is already running. A card member
who lets their own window lapse releases the case immediately, because the
merchant's clock never started and would otherwise wait forever.

## 3. A missed deadline has a direction

`engines/deadline_outcome.py`. The score answers "what does the evidence show?"
and cannot answer "what happens when one side never answered?" - absence is a
burden left undischarged, and burdens point somewhere.

```
card member misses their window   -> AUTO_DENY      the claim is theirs to make
merchant misses their window      -> AUTO_APPROVE   burden is theirs; silence never discharges it
both answered, evidence balanced  -> ESCALATE       a judgement, not more paperwork
still inside the window           -> the gate holds the case and keeps asking, by name
```

"Missed" means *did not supply acceptable evidence*, so uploading the wrong
document repeatedly until the clock runs out is a miss - and the sender is told
so, by name, each time there is still time to fix it.

An integrity flag still outranks all of this: a flagged case is never
auto-resolved, and the override is recorded as `applied: false` with the reason.

**Deliberately absent:** a "window still open -> REQUEST_MORE_EVIDENCE" branch.
An earlier version had one and it was wrong twice - it fired on demo runs that
resolve a case directly without passing the gate, turning a legitimate
AUTO_APPROVE (every item supplied, evidence one-sided) into a request for
evidence nobody was waiting on. That case belongs to the gate, which already
holds the dispute and names every outstanding item.

## 4. Demo windows

`DEMO_DEADLINES=1` with `CARD_MEMBER_WINDOW_SECONDS=120` /
`MERCHANT_WINDOW_SECONDS=180`, so expiry - the most important behaviour in the
product, and the one that stops a party freezing a dispute by silence - can be
shown in four minutes rather than a day. Off by default, printed at startup, and
reported as `deadlines.demo_windows` in the API, so a two-minute clock can never
be mistaken for the policy. `DEADLINE_SWEEP_SECONDS=5` (60s cannot police a
two-minute window); reminder intervals scale to the window rather than sitting
at six hours.

## 5. `/api/system` was naming the wrong classifier

It reported a hardcoded `"BART-large-MNLI (zero-shot)"` long after the backend
moved to `deberta-v3-large-zeroshot-v2.0`. The preflight told the truth and the
API contradicted it, in a system whose central claim is that the badge shows
what actually ran. It now asks the loaded adapter.

**Watch for the recursion.** `system_info.resolve_ai_mode()` is what the
classifier factory asks which backend to build, so it must **never** call
`get_classifier()`. A first attempt did, and the resulting `RecursionError`
surfaced disguised as `"torch/transformers not installed"` - strict mode refused
to start, blaming a package that was installed and importable. It now reports
the adapter already built, or the checkpoint that *would* be loaded.

## 6. State of the suite

135 tests pass (was 121). New: `tests/test_deadline_outcome.py` - 14 tests over
the outcome rules, clock anchoring, once-only stamping, demo-window opt-in, and
rejected evidence reopening a requirement.

`tests/conftest.py` now blanks `GEMINI_API_KEY` and forces `DEMO_DEADLINES=0`:
`frictionless/.env` carries a live key and two-minute windows, and
`config._load_dotenv` picks both up, which would have put a network call in
every document test and had the suite asserting demo timings instead of policy.

---

# Addendum 2 — classification, alias consistency, and a repeatable demo

## 7. The analyst is not a party to the dispute

`EvidenceRequest` was written for the two SIDES and rendered unchanged to the
analyst, so their case view read **"Evidence you provided"** over a merchant's
QC record and offered an upload button — inviting an analyst to file evidence as
nobody in particular. It is now viewer-aware (`req.audience === "analyst"`):
read-only, every item attributed (`Provided by Card member` / `by Merchant`),
outstanding items shown as `awaited from <party>`.

## 8. Classification: a chooser, not 36 independent scorers

The primary demo case classified **QD-04 "Defective / does not work"** at 0.548.
It is QD-01: *"when I opened the box the laptop screen was cracked"*. Zero-shot
entailment scores each label independently, and "cracked screen" entails "does
not work" about as strongly as it entails "damaged" — the runner-up was QD-01 at
0.391. The distinction that matters, *arrived broken* vs *stopped working*, is a
discrimination between candidates, which independent scoring cannot make.

`models/classification/gemini_classifier.py` shows the model the whole taxonomy
at once. QD-01 at **0.98**, and "worked for two weeks then stopped turning on"
still QD-04. The taxonomy comes from `configuration/taxonomy.yaml`; nothing
about it is written in the adapter.

`_WithLocalFallback` wraps it, because constructing the adapter only proves a
key exists — it makes no network call, deliberately, so the first evidence of an
exhausted quota arrives mid-dispute. On failure it classifies locally and the
result **names the backend that actually answered**.

## 9. The gate and the scorer were reading different evidence

`evidence_rules.yaml` declares alias families — `merchant_qc_record`,
`merchant_packaging_qc` and `merchant_packaging_photo` are one family.
`evidence_engine.collect` resolved them; `decision._by_item` did not. So a
merchant who uploaded a QC record was told by the gate that everything had been
received **and simultaneously scored** as *"merchant provided none of the 1
required document(s) — burden of proof not discharged"*.

Fixing it naively broke the curated ground truth, and the reason is worth
keeping: Rahul's merchant owes **two** items from that one family, and once
aliases resolved, the single packaging photograph he did send matched both names
and scored 2/2. A merchant who produced one of two things was recorded as having
produced everything, and *"Merchant cannot show pre-shipment QC"* silently
flipped.

So requirements now **claim** rows and a claimed row is spent: one file, one
requirement. Both halves resolve aliases; neither double-counts.
`tests/test_alias_consistency.py` pins both directions.

## 10. The E2E was not idempotent, and that hid the bug above

Step 3 asserts Rahul's outcome. **Step 4 attaches a QC record to that same
case** and step 5 overrides its action. So the second run asserted against a case
the first run had changed. It passed anyway for months — because the added
evidence was filed under a name the scorer did not resolve. Fixing alias
resolution let the scorer finally see it, and the assertion started failing.

`services/demo_reset.py` + `POST /api/demo/cases/{demo_key}/reset` (analyst only,
curated cases only) restores a case to what `build_db` seeded — evidence,
decision, audit trail, notifications and clock anchors. The E2E resets before
asserting. **Verified idempotent: three consecutive runs, all green.**

Also removed from step 3: point constants measured in DEMO mode (+0.415, 82%,
similarity 0.82) that tested only that nobody had switched the real models on,
and an assertion that every image carries analysis — `product_listing` is the
Stage-A *reference*, deliberately never analysed. They now assert what those
numbers have to mean: decisive for the card member, confident enough to
auto-resolve, and a similarity that a model really produced.

## 11. Quota is the binding constraint on this key

`generate_content_free_tier_requests`, **limit 20 per day, per model**. One
dispute costs a classification plus one call per image and per document.

Two mitigations, both in `ai/`:

* **`cache.py`** — content-addressed on SHA-256(file) + the exact question +
  model. Every call is `temperature=0`, so re-reading a file that has not
  changed is pure waste; and if the same evidence could yield two readings the
  audit trail would be meaningless. Cache hits are also instant, against 17–31s.
* **Per-stage models** (`GEMINI_MODEL_DOCS` / `_VISION` / `_CLASSIFY`) — the
  quota is per model, so each stage gets its own budget instead of three stages
  racing for one.

A paid key makes both unnecessary; point all three at one model.

## 12. State of the suite

**139 tests pass** (was 135). E2E green and repeatable. Frontend builds, `tsc
--noEmit` clean.

---

# Addendum 3 — Amex reason codes corrected, and the region unified

Applied from `REASON_CODE_CORRECTION_SPEC.md`, audited against the supplied
`Dispute codes.xlsx` (sheet *Amex Code mapping*) and Amex's published
*Chargeback Codes: What They Mean* (AU). Both sources agree; the shipped config
disagreed with both.

| | before | after |
|---|---|---|
| Mappings changed | — | **26 of 36** |
| Codes carrying the wrong description | 8 | 0 |
| Codes that do not exist in any Amex guide | 3 (`4541`, `4555`, `4557`) | 0 |
| Distinct codes emitted | 14 | **16** |
| Types mapped to `4553` | **17** | **8** |

**The three that did not exist mattered most.** `4555` was the
`default_reason_code`, so every unmapped type — `QD-08` and `FR-04` among them —
emitted a fabricated code. The default is now `4754`, which is real.

**`4512` and `4534` were swapped.** `4512` "Multiple Processing" is the duplicate
code; `4534` "Multiple ROCs" is a fraud-denial code. Every duplicate-charge
dispute was being filed under a fraud code and every unrecognised-transaction
under a duplicate code.

**Five codes were labelled "Fraud" and none of the five is a fraud code**
(`4507`, `4512`, `4513`, `4515`, `4517`). They are amount, duplicate, credit,
paid-by-other-means and request-for-support codes respectively.

**All five NR types were filed under `4553` "Not As Described".** Non-receipt
under a quality code is the kind of mismatch an issuer bounces. They now use
`4554` "Goods And Services Not Received", which exists for exactly this, covers
*partial* receipt (so `QD-05` missing-parts joins them) and covers services
throughout (so `SP-01/02/03/05` join them too).

## Region unified

`network_mapping.yaml` emitted AU numeric codes while `rules_kb.yaml` used US
alphanumeric ids (`AMEX-C32`, `AMEX-D11`, `AMEX-F10`). One system quoting two
regions' schemes is an inconsistency in itself: an analyst reading "AMEX-C32"
beside reason code 4553 has no way to know they are the same rule.

KB ids are now the AU codes the mapping emits — `AMEX-4553-R1`, `AMEX-4553-R2`
(4553 carries two distinct reasons in the guide), `AMEX-4554`, `AMEX-4512`,
`AMEX-4513`, `AMEX-4540`, `AMEX-4521` — so a citation and a reason code are the
same identifier. `AMEX-F10` had been serving both fraud and authorisation
disputes; those are different rules and are now `4540` and `4521`.

US equivalents are recorded in the spec (§6) should the deployment ever target
that market.

## Not reconciled, deliberately

The supplied workbook defines a **CR family** (cancellation / return /
recurring, 6 types) this taxonomy does not have, and this taxonomy defines an
**FR family** (fraud, 6 types) the workbook does not. Both total 36 — but not
the same 36. That divergence is a finding to present, not something to paper
over in a config file. The three malformed supplied rows (`QD-1`, `FR-07`,
`XX-01`) were artefacts of mapping one scheme onto the other and are removed;
`_normalize_code` still handles format variants at runtime.

## Tests

`tests/test_taxonomy_mapping.py` rewritten. The previous version asserted the
shipped values back to themselves, which is precisely why eight mislabelled
codes and three fabricated ones survived a green suite. It now checks the
mapping against the guide: every emitted code must be declared, every taxonomy
type must be mapped, non-receipt must not be a quality code, `4512`/`4534` must
stay unswapped, `4553` must not exceed 8 types, and `rules_kb.yaml` must use the
same region as the mapping.

**150 tests pass** (was 139). E2E green. A live non-receipt case now emits 4554.

---

# Addendum 5 — an unusable photograph was counted as delivered evidence

Reported: a card member uploaded a photograph that showed no damage, the
merchant supplied a strong QC record, and the case **escalated** where it should
have denied. Two defects, and the second was hiding inside the first.

## The photograph was rejected by every reader and still counted

```
relevance gate   usable=false, predicted="label", confidence 0.998
Stage B          damaged=None  "not usable as condition evidence"
vision model     usable_as_condition_evidence=false
```

Three independent readers agreed the file evidenced nothing — and the gate still
recorded the card member as **complete**, because something had been uploaded
under the right item name. `evidence_engine.rejection` only ever read
`analysis["document"]`; photographs had no rejection path at all. So the
deadline rule never saw a failure, and with no failure to act on the case fell
through to `both_complete_balanced` → ESCALATE.

`_image_rejection` now covers three unambiguous verdicts: the relevance gate
ruled the photo out, the vision model says the condition cannot be judged, or
Stage A says the photograph shows a different product. **"Cannot tell" is
deliberately not one of them** — a photograph the models cannot interpret is
weak evidence, and weak evidence is the scoring engine's business, not the
gate's.

## The score paid the claimant for their own unreadable photo

`_qd_product_condition` returned **+0.15 at 42% weight** with the note *"no
reference image for this purchase"*. That branch exists for a good reason — when
the system holds no listing image, its own missing data must not be charged to
the customer. But it fired here too, where the real cause was that the card
member's photograph was a printed label. Two very different failures, one
answer, and it favoured the party whose evidence had failed.

The two are now distinguished. Our missing reference still scores +0.15; a photo
that cannot show the item's condition scores 0.0 and says so.

## What it does now

Measured on the reported case, re-assessed:

```
before   ESCALATE_TO_ANALYST   score -0.070
after    AUTO_DENY             score -0.134
         rule: card_member_window_expired  (superseded ESCALATE_TO_ANALYST)
         "The card member did not supply acceptable evidence within their
          window (customer photo still outstanding)."
```

Note the shape of the fix: the unusable photo does **not** deny instantly. It
puts the requirement back on the outstanding list, so while the window is open
the card member is told *"this photograph does not show the item's condition —
it reads as a label"* and asked for another. Only when the window closes with it
still unusable does the existing deadline rule deny. Same treatment a mis-filed
document already had, and fairer than an instant denial.

168 tests pass (was 164). E2E green.

---

# Addendum 6 — three ways the new rejection logic rejected valid evidence

The photograph-rejection path added in Addendum 5 was too broad in three
distinct ways. All three surfaced within a day, two of them by flipping curated
cases whose ground truth had held for months.

## 1. Every image was judged on whether it showed damage

`usable_as_condition_evidence` answers "can the disputed item's condition be
judged from this photo?". That is the right question for the card member's
damage photograph and the wrong question for every other image. The merchant's
`merchant_packaging_photo` was rejected because *"the laptop is shown with the
lid closed, so the screen condition cannot be verified"* — true, and irrelevant.
It evidences packaging.

`CONDITION_EVIDENCE_ITEMS` now scopes that test to the items whose job is to
show condition. A listing, a packaging photo and a delivery photo answer their
own questions.

## 2. A wrong-item photograph was rejected for showing the wrong item

`sara-wrong-product`: ground truth CARD_MEMBER, score **+0.768**, and it
**auto-denied** — because both her photographs were thrown out as
`wrong_product`. Her claim is that the wrong product arrived. The photograph
showing a different product than she ordered is the proof, not a defect in it.

Identity mismatch is now only a rejection when the mismatch is not itself the
allegation (`claim != "mismatch"`).

## 3. SVG was sent to a model that cannot render it

`doc_return_policy.svg` and `doc_qc_checklist.svg` were refused with *"This
image does not contain any readable text"* — while the local extractor read 734
and 673 characters from them. The vision model cannot rasterise SVG. It received
markup, truthfully reported seeing nothing, and that verdict overrode a perfect
local read.

Three changes:

* `gemini_reader.can_see()` — only png/jpg/webp/gif/bmp/tif/pdf go to the vision
  model.
* `gemini_reader.read_text()` — for formats it cannot render but the local
  reader extracted exactly (SVG text nodes, a PDF text layer), the **text** goes
  up for typing. The judgement about what a document IS is still the model's; it
  just does not need to squint at markup to make it.
* The document engine now extracts **first** and treats a model that returned
  no text while the local reader got a full page as not having seen the file at
  all — its verdict is discarded rather than allowed to reject the document.

Readings now record `via` (`vision` or `extracted text`) and the UI shows it, so
"the model read it" never means "the model was handed text somebody else read".

## Why the scores looked wrong

Both flipped cases showed a **positive** score with AUTO_DENY, which is not
reachable from the score bands — `AUTO_DENY` needs `max_score: -0.70`. Any
positive-score denial is the deadline rule firing, and the deadline rule only
fires when a party is incomplete. Both were incomplete only because valid
evidence had been rejected.

**Ground truth back to 8/8. 172 tests pass. E2E green.**
