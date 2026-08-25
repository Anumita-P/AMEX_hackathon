# How we got here

Every design in this system replaced an earlier one that we measured and
rejected. This file is the through-line: what we tried, what the numbers said,
and why we changed course. Individual commits explain their own change; this is
the arc across them.

It exists because "we iterated" is worth nothing without the dead ends.

---

## 1. Classification: from a keyword table to a calibrated zero-shot model

**First:** a deterministic keyword matcher over the 36-type taxonomy. Fast, and
it collapsed on any wording it had not been given.

**Then:** BART-large-MNLI zero-shot with bare category labels as candidates.
Better, but confidence was unusable — the softmax spread depends on how many
candidate labels you pass, so the same case scored differently as the taxonomy
grew.

**Now:** DeBERTa-v3-large-zeroshot-v2.0 with a hypothesis template
(`"The customer's complaint is about {}."`) and **margin-based confidence** —
top score over top-plus-runner-up, which is independent of candidate-set size.

Held-out: **18/18 category**, and 5/5 on unseen text written fresh.

**The gate had to become per-backend.** A single confidence threshold applied to
both models was what made every real case fall below it — the two backends emit
confidence on different scales. `classification_gates` in `decision.yaml` keys
the threshold to the model name, and the operating point was chosen from a
measured curve (0.50 → 89% type, 0.60 → 88% type at 100% category, 0.70 → 100%
type but covering only 56% of cases). **0.60 adopted.**

---

## 2. Damage assessment: from asking a model a question to fitting a head

**First:** BLIP-VQA — literally asking "is this product damaged?". It answered
confidently and could not grade severity.

**Then:** CLIP zero-shot over four damage classes. Better ordering, still
uncalibrated.

**Now:** a **logistic head fitted on frozen CLIP ViT-L/14 features**, trained on
9,959 labelled real photographs.

Held-out on 2,522 real photos: **0.9655 binary**, **0.8561 severity**,
**Brier 0.0252**.

**Why a frozen encoder plus a fitted head, not fine-tuning:** every prediction
traces to a coefficient you can inspect, the encoder stays a known quantity, and
retraining costs minutes on a laptop. Fine-tuning would buy a little accuracy
and cost the auditability, which is the wrong trade for a system that has to
explain itself to a bank.

**The corpus itself was a dead end first.** A reference set built from
AI-generated e-commerce images scored **63.9% on 638 real photographs — exactly
the base rate.** It had learned nothing transferable. And removing MVTec AD from
the training mix *improved* accuracy, so it went.

---

## 3. Product identity: three thresholds, and the one we did not ship

The hardest single question in the system, and the most instructive.

**First:** image-to-image similarity against the listing photo, thresholded at
0.35. **Vacuous.** Every cross-category pair cleared it — a leather shoe scored
**0.660** against a laptop listing — because CLIP image embeddings of
manufactured goods sit in a narrow high band regardless of subject. Stage A was
asserting a check it was not performing.

**Then:** image-to-**text** against the product description at 0.17, derived from
66 demo pairs where correct (0.179–0.287) and wrong (−0.022–0.161) did not
overlap.

**Then we tested it properly** — 840 real photographs across four product
categories (`scripts/eval_stage_a.py`). **The clean separation did not survive:**

```
correct pairings  n= 840   0.124 .. 0.308
wrong pairings    n=2520  -0.014 .. 0.225      <- overlaps the correct floor
```

94.0% true accept, 7.5% false accept. **A margin that looked decisive on 66
pairs was an artefact of the sample size.**

**Prompt ensembling** over six caption templates (what the CLIP paper itself
does) lifted the correct floor 0.118 → 0.133. Threshold re-swept on the measured
curve to **0.19** — 91.4% true accept, 5.1% false accept.

**Why above the balanced-accuracy midpoint:** the two errors do not cost the
same. A false reject drops `product_condition` from ~+0.79 to +0.10, pushing the
case out of the auto-decide bands into ESCALATE — a human then looks at the
photograph. A false accept lets a photograph of something else count as the
transacted product, and that path can reach AUTO_APPROVE with no human in the
loop. **Escalation is a safety net for the first error; there is no net for the
second.**

**The approach we measured as better and did not ship:** softmax over candidate
descriptions scored **96.7% argmax accuracy, p(true) median 1.000** — better on
both error types at once, because it needs no threshold. It is not in the
product because a *generic* contrast set fails on exactly the cases that matter:
with "headphones, earphones or audio equipment" in the set a genuine headphones
photo scored **0.005 and was rejected**; without electronics in the set a cracked
phone scored **0.740 for headphones and was accepted**. The fix is to draw
candidates from the merchant's own catalogue, which is what the 96.7% run used.
That needs plumbing, not a better word list.

**And the honest limit:** CLIP establishes *category*, never *instance*. A
different model of the same product scores as similar to the listing as the
genuine article — measured, a wrong headphone model at **0.713** beat a genuine
laptop at **0.693**. So a wrong-item claim is settled by the SKU record, and
`instance_verified` returns `None` rather than guessing.

---

## 4. The relevance gate: removing the question instead of tuning the answer

A severity model asked "how damaged is this?" must answer something. Asked about
a printed barcode label, the trained head answered **p(damaged) = 0.713** — and
that number multiplies into a refund.

Tuning the answer was the wrong move. **The question is removed instead:** a
zero-shot photograph-type classifier (condition / label / catalogue / scene /
screenshot) runs first, and anything that is not condition evidence never reaches
Stage B. The case degrades to "cannot tell from this", which the decision engine
already routes to a human.

**7/7 on the demo set with zero false accepts.** The clearest single
demonstration: a clean studio shoe photograph with no visible damage is gated as
`catalogue` at 0.994 — and the damage head, asked anyway, calls it
**severe at 0.90**.

The prompts mattered more than the model. An early version described a
screenshot as "a screenshot of a phone screen", which rejected genuine
photographs of cracked phone screens. Describing the *content* instead of the
device fixed it.

---

## 5. Rules: from a hand-written dictionary to retrieval over the real books

**First:** a Python dict of rule summaries someone typed.

**Now:** **403 active passages** parsed from the actual Amex Merchant
Regulations, the Merchant Operating Guide and the RBI Master Direction, indexed
with **BM25 + dense embeddings fused by reciprocal rank**, and filtered
**point-in-time** — the edition in force on the *transaction* date, not today.

Passages are **quoted, never paraphrased.** "Within two complete billing cycles"
cannot be summarised safely.

**The discovery that justified it:** the Amex rulebook already contains the
evidence matrix we had hand-written. We were maintaining by hand a table the
source document defines.

**And it changed a number we had wrong three times.** The merchant response
window was hardcoded 20 days in one notification, computed as 14 in the frontend,
and neither matched the rules. §5.5 sets **twenty days generally, ten where the
merchant and the Card are both in India, five in Argentina**. It is now
retrieved per dispute and carries its citation. Nothing in the UI computes a
legal deadline any more.

---

## 6. The pipeline became two phases, because one phase scored empty cases

Filing used to run the full twelve stages immediately. That scored a case with
**nothing in it** — no photograph from the customer, no QC record from the
merchant, because neither had been asked yet. The engine did the only honest
thing available and escalated, every single time.

**Now:** intake runs on filing (classify, map the reason code, work out what this
type requires, ask both parties), and **assessment waits.** It starts when both
sides have supplied what was asked, or when their windows close — because a
merchant who ignores the request cannot hold a customer's money hostage by
silence.

---

## 7. Reading documents: identifiers, then meaning

**First:** OCR extracted *identifiers only* — amounts, SKUs, tracking numbers,
auth codes — and compared them to the transaction record.

**The test that exposed the limit:** two delivery notes, generated from the same
template, read at the same confidence. One recorded a parcel **signed for and
sealed**; the other **left at the door with the carton crushed**. They scored
**identically**, because nothing read the words.

**Now:** claims are tested against the document's own sentences by NLI
entailment, using the DeBERTa checkpoint already loaded, and every finding quotes
the sentence it came from. On one real case: **ESCALATE +0.112 → AUTO_APPROVE
+0.462**, from the paperwork alone.

Two mechanical fixes were needed to make it work on real documents. A genuine
return policy was typed `delivery_record` because the bare word "delivery"
matched inside *"within 7 days of delivery"* and first-match won — phrases must
be specific, matching ignores spacing, longest match wins. And a clause split
across two OCR lines scored **0.522 instead of 0.997**, so claims are now tested
over overlapping windows of consecutive fragments, because line breaks fall where
the layout put them, not where the sentence ends.

**Two readers now coexist deliberately** — the offline NLI one and Sayantika's
vision-model one. Neither subsumes the other: NLI quotes exact sentences and runs
free and offline; the VLM survives out-of-order OCR fragments that defeat
sentence-level reading. Neither has been *measured* as better, so neither was
deleted.

---

## 8. Scoring: where measurement found what review did not

The decision is three layers — per-item strength, per-dimension signal, weighted
sum — and only the vision inputs were ever fitted. The rest is expert judgement,
which is defensible for adjudication but means the *ordering* is trustworthy and
the *magnitudes* are not.

Measurement found what reading the code did not:

- **`_qd_merchant_docs` ran backwards.** A merchant who produced nothing scored
  −0.80, strongly in their own favour — while `burden.py` and the explanation
  shown to the customer both said an undischarged burden leans to the card
  member. **The text said one thing and the arithmetic did the opposite.**
- **`weights.AR` named a dimension the engine never computed**, so 15% of every
  authorisation decision was a constant zero, while a signal it *did* compute had
  no weight and was discarded. The curated set has no AR case, which is why 8/8
  never caught it.
- **30% of the QD weight sat on evidence the dispute never asks for.** QD-04
  requires three items; the table also weighted `delivery_proof` and
  `return_policy`, so those cases were docked for records no party had been asked
  to produce.
- **A proven SKU mismatch moved the final score by +0.012.** A contradiction was
  being treated as a rounding error, capped at ±0.08 on a strength the
  dimensions barely read. It is now a verdict on the document: **+0.476.**
- **`scripts/audit_weights.py`** measures nominal weight against reachable
  signal range. Several dimensions cannot reach half the range they are weighted
  for — `QD/delivery_proof` at nominal 0.10 has an effective weight of **0.02**.

**Deliberately not retuned.** Fixing magnitudes needs outcome data the project
does not have, and swapping one set of unmeasured constants for another is not
progress. The structural defects were fixed; the numbers wait for evidence.

---

## 8b. And the fix that was itself too broad

Rejecting bad evidence was right. The first version of it rejected too much, and
**two curated cases whose ground truth had held for months flipped** — both
presenting as a strongly *positive* score with AUTO_DENY, which is not reachable
from the score bands at all. A positive-score denial is always the deadline rule,
and the deadline rule only fires when a party is incomplete. Both were incomplete
only because valid evidence had been thrown out.

Two causes, both instructive:

- **Every image was judged on whether it showed damage.**
  `usable_as_condition_evidence` is the right question for the card member's
  damage photograph and the wrong one for every other image. The merchant's
  packaging photo was rejected because "the laptop is shown with the lid closed,
  so the screen condition cannot be verified" — **true, and irrelevant.** It
  evidences packaging. The test is now scoped to items whose job is to show
  condition.
- **An unusable photograph still counted as delivered.** The relevance gate said
  `usable=false` at 0.998, Stage B said `damaged=None`, the vision model agreed —
  three independent readers concurred the file evidenced nothing, and the gate
  still recorded the card member as complete, because *something had been
  uploaded under that item name.*

The second one is section 9's pattern again, from the opposite direction: not a
result nothing read, but **three results that agreed and one place that did not
ask.**

---

## 9. What every one of these has in common

The thing that repeatedly went wrong was not the models. It was **a computed
result that nothing downstream read**:

- vision analysed an uploaded photo, and scoring took the flat base reliability
  for its item type because the routing checked `kind == "image"` and an upload
  is `kind == "upload"` — **0.45 WEAK instead of 0.66 MODERATE**
- OCR reported `char_count: 0` on a passport photograph filed as a return policy,
  and the item still scored **0.65**, the reliability of its *name*
- the document engine typed a file `delivery_record` while it sat in the
  return-policy slot, and nothing compared the two
- the gate said "evidence complete on both sides" while the scorer said "1/2
  provided" and asked for evidence it could not name
- three readers agreed a photograph evidenced nothing, and the gate counted the
  party complete because a file existed under that item name

Every one is the same failure: **the model ran, produced a clear answer, and the
number that reached the decision came from somewhere else.** That is the lesson
worth carrying — in a pipeline this deep, wiring is where the correctness goes,
and only end-to-end measurement finds it.
