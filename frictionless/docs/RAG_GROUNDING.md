# Evidence Grounding & Retrieval-Augmented Reasoning

> Workstream owner: Soham Shah · Frictionless (AMEX Codestreet)
> Companion to Parts 1–8 of the technical documentation. This part covers the
> retrieval and grounding layer added on top of the existing 10-stage pipeline.

## 1. Scope and thesis

The existing system separates concerns cleanly:

```
ML for understanding.  Rules for deciding.  Humans for uncertainty.
```

This workstream strengthens the *understanding* half without touching the
*deciding* half. Concretely: the vision stage currently emits two numbers —
`severity_score` and `confidence` — that flow directly into the refund
calculation. One is inferred from a free-text VQA answer by string matching;
the other is a hard-coded constant. This part replaces both with
retrieval-grounded estimates, and adds citation-backed retrieval to the
reasoning layer.

**Invariant preserved throughout:** no language model emits a score or an
action. Retrieval establishes what is true; the deterministic engine decides
what is fair; generation may only narrate facts that already exist.

## 2. Why grounding, precisely

Two distinct mechanisms share the name:

**Perceptual grounding** — a VLM's answer must be anchored in the pixels, not
in its language prior. When BLIP-VQA answers "severe", it is largely completing
a sentence. Two remedies apply: *region grounding* (show where in the image the
evidence is) and *exemplar grounding* (compare against retrieved, labelled
reference images so severity is estimated by nearest-neighbour vote over known
examples rather than asserted by a decoder).

**Textual grounding** — every clause of an explanation must trace to a
retrieved, cited source, with a verifier confirming the prose is entailed by
the retrieved facts.

This workstream implements both.

## 3. The measured problem (Step 0 result — COMPLETE)

`scripts/baseline_compare.py` runs every curated case under one `AI_MODE`,
records the full decision trace, and diffs two runs.

```
python scripts/baseline_compare.py run --mode demo
python scripts/baseline_compare.py run --mode real
python scripts/baseline_compare.py compare \
    evaluation/baseline_demo.json evaluation/baseline_real.json
```

Both runs are recorded. Backends actually loaded in the REAL run:
BART-large-MNLI (real) · CLIP ViT-L/14 (real) · BLIP VQA Base (real).

| case | type demo | type real | score demo | score real | Δ | action demo | action real |
|---|---|---|---|---|---|---|---|
| D-2026-07821 | QD-01 | **AR-02** | +0.415 | +0.087 | −0.328 | AUTO_APPROVE | **ESCALATE_TO_ANALYST** |
| D-2026-07834 | NR-01 | NR-01 | −0.751 | −0.751 | 0.000 | AUTO_DENY | AUTO_DENY |
| D-2026-07840 | BA-01 | BA-01 | +0.770 | +0.770 | 0.000 | AUTO_APPROVE | AUTO_APPROVE |
| D-2026-07852 | BA-04 | BA-04 | +0.385 | +0.385 | 0.000 | REQUEST_MORE_EVIDENCE | REQUEST_MORE_EVIDENCE |
| D-2026-07860 | FR-06 | FR-06 | +0.470 | +0.470 | 0.000 | ESCALATE_TO_ANALYST | ESCALATE_TO_ANALYST |
| D-2026-07867 | QD-03 | QD-03 | +0.674 | +0.672 | −0.002 | AUTO_APPROVE | AUTO_APPROVE |
| D-2026-07875 | SP-01 | SP-01 | +0.207 | +0.207 | 0.000 | REQUEST_MORE_EVIDENCE | REQUEST_MORE_EVIDENCE |
| D-2026-07881 | QD-01 | **AR-02** | +0.120 | +0.087 | −0.033 | ESCALATE_TO_ANALYST | ESCALATE_TO_ANALYST |

```
action agreement  7/8 (88%)      type agreement  6/8
mean |Δscore| 0.045              max |Δscore| 0.328
classification confidence  demo 0.82–0.97, 0/8 below gate
                           real 0.15–0.39, 8/8 below gate (gate = 0.65)
```

**Non-image, correctly-classified cases move by exactly 0.000.** The engine is
deterministic and the harness is not noisy; every deviation below is attributable
to a specific defect.

### 3.1 Diagnosis — three independent defects, all on the image/understanding path

**(a) The confidence gate is calibrated to the wrong model.**
`DeterministicClassifier` computes `top/(top+second+2.0) + 0.28`, which yields
0.82–0.97. BART-large-MNLI softmaxes over **36 labels**, so a strong top-1 is
0.34 (12× chance, but a low absolute number). The gate
(`classification_confidence_gate: 0.65`) was tuned against the first and applied
to the second, so **in REAL mode every case is flagged
`requires_human_classification`** — the system declares it cannot classify
anything the moment real AI is switched on. It also propagates:
`w_classification: 0.24 × cls_conf` drops decision confidence from 0.81 to 0.20
on the flagship case.

**(b) BART zero-shot misclassifies QD-01 → AR-02 on two of eight cases.**
AR-02's label string is *"Amount differs from authorization"*; Rahul's text ends
*"I want a full refund of the 75000 rupees I paid."* The amount language pulls
entailment toward the label. The cascade is total:

```
QD-01 -> AR-02   category QD -> AR
                 evidence requirements change: authorization_record +
                     receipt_or_invoice now missing and CRITICAL
                 dimension set changes: product_condition is DROPPED
                 -> the damage photograph is never consulted at all
                 contribution +0.241 -> absent
score +0.415 -> +0.087   action AUTO_APPROVE -> ESCALATE_TO_ANALYST
```

**(c) The CLIP threshold rejects all genuine customer evidence (D1, confirmed).**
Measured combined similarities across the corpus:

| image | i2i | i2t | combined | ≥ 0.70? |
|---|---|---|---|---|
| Product listing (compared to itself) | 1.000 | 0.256 | **0.702** | ✅ |
| Customer damage photograph | 0.693 | 0.194 | **0.493** | ❌ |
| Merchant packaging photograph | 0.684 | 0.150 | **0.470** | ❌ |
| Geo-tagged delivery photograph | — | — | **0.043** | ❌ |
| Photo of received headphones | — | — | **0.510** | ❌ |
| Packaging SKU label | — | — | **0.321** | ❌ |
| Customer photo of desk surface | — | — | **0.478** | ❌ |

**The only images that clear 0.70 are the listing images compared against
themselves** (`i2i = 1.000`). Note `i2t` sits at 0.15–0.26 — exactly CLIP's
compressed image–text cosine range. The customer damage photo scores
`i2i = 0.693`, which is a *correct* match signal; the 0.4 weight on the
compressed text term drags the combination below an absolute threshold that was
never derived from CLIP's own distribution. Every genuine piece of customer
evidence is therefore declared a product mismatch.

**(d) BLIP-VQA is inverted on the two images that matter (D2, D3, confirmed).**
Raw answers on D-2026-07821:

| image | Q1 "Is the item damaged?" | Q3 "severe, moderate or minor?" | result |
|---|---|---|---|
| Customer photo of a **cracked screen** | `'no'` | `'minor'` | `damaged=False, severity_score=0.0` |
| Merchant packaging, **undamaged** | `'yes'` | `'minor'` | `damaged=True, severity_score=0.33` |
| Product listing, undamaged | `'no'` | `'minor'` | `damaged=False` |

Q3 returns `'minor'` on **every** image, including ones it just called
undamaged — the three-way choice question is not being answered, it is being
completed from a prior. `confidence` is `0.75` on every row: the hard-coded
constant, visible in the data. Demo→real, the cracked-screen severity moves
`0.90 → 0.00`.

### 3.2 How a pixel becomes a refund

For D-2026-07821 (`QD-01`, claim `damage`, ₹75,000 at risk), DEMO path:

```
scoring.strength_for_image      0.18 + 0.40(0.82) + 0.35(0.90)(0.86)   = 0.78
  + corroboration                                                       ≈ 0.87  STRONG
decision._qd_product_condition  0.40 + 0.50(0.87)(0.5 + 0.5(0.86))     = 0.805
  x weight product_condition                                      0.30 = +0.241
final score                                                             = +0.415
threshold AUTO_APPROVE                                                  ≥ +0.40
```

The image supplies ~58% of the margin and the case clears the band by 0.015.
`severity_score` and `confidence` are load-bearing on the refund — and in REAL
mode they are 0.00 and a constant.

### 3.3 What this justifies

The published headline results hold in DEMO mode only. This is not a
presentation problem to be worked around; it is the exact problem retrieval
grounding solves, and having measured it end to end is a stronger position than
never having run the comparison. Three remedies, one mechanism:

| Defect | Remedy |
|---|---|
| (a) gate calibrated to the wrong model | per-model calibration from a measured distribution, not a shared literal |
| (b) zero-shot label attraction | **retrieval-augmented classification** — k-NN over labelled dispute texts instead of entailment against 36 label strings |
| (c) CLIP absolute threshold | **calibrated threshold** from the corpus's same-class vs cross-class distribution |
| (d) VLM severity + fake confidence | **k-NN severity over labelled exemplars**; confidence = VLM/retrieval agreement; abstain when they disagree |

Retrieval is the common answer to all four: replace numbers asserted by a model
with numbers derived from a reference distribution a human can inspect.

## 4. Defects this workstream closes

| # | Location | Defect | Status |
|---|---|---|---|
| D0 | `configuration/decision.yaml` `classification_confidence_gate` | 0.65 gate calibrated against the demo classifier; BART's 36-way softmax puts 8/8 cases below it | **measured** |
| D1 | `models/vision/clip_model.py:63` | fixed 0.70 threshold on an uncalibrated similarity; only self-comparisons pass | **measured** |
| D2 | `models/vision/blip_vqa_model.py:63` | `confidence=0.75` hard-coded, multiplied into the refund path | **measured** |
| D3 | `models/vision/blip_vqa_model.py:55-57` | severity by substring match; Q3 answers `'minor'` unconditionally | **measured** |
| D4 | `engines/vision_engine.py:24-32` | Stage A / Stage B branch is dead logic — both arms call `assess()` identically | code read |
| D5 | `services/pipeline.py:131` | `kind="upload"` evidence has `asset_path=None` and is never analysed | code read |
| D6 | `engines/reasoning.py:11-18` | documented as "RAG"; implemented as a 6-entry dict lookup — no query, no ranking | code read |
| D7 | `models/classification/bart_mnli.py` | zero-shot label attraction: QD-01 → AR-02 on 2/8 cases | **measured** |

D6 is the documentation-integrity defect: the claim appears in the submitted
design document, so the honest resolutions are to implement retrieval or to
withdraw the claim. This workstream implements it.

## 4b. Shipped — measured before and after

### The yardstick

Early runs scored REAL against the DEMO run. That was the wrong measure: DEMO is
a hand-tuned reference, so scoring against it rewards *imitating the hand-tuning*
rather than being right. The curated cases carry a `ground_truth` block written
independently of the engine (`true_type`, `fair_outcome`), and
`scripts/run_evaluation.py` already defines the mapping from a fair outcome to
the set of acceptable actions. `baseline_compare.py` now scores against that.

It matters: D-2026-07881's ground truth is `HUMAN_REVIEW` — *"genuinely
inconclusive; correct behaviour is escalation"* — and **both**
`ESCALATE_TO_ANALYST` and `REQUEST_MORE_EVIDENCE` satisfy it. Measured against
DEMO the case looked like a regression; measured against ground truth it is
correct.

### Result

```
                                   BEFORE (real)        AFTER (real)
ground-truth OUTCOME correct           -                  8/8
ground-truth TYPE correct              -                  7/8
cases below the confidence gate       8/8                 1/8
classification confidence         0.15-0.39           0.55-0.99
unit tests                        44 pass             49 pass  (5 added)
```

| case | before | after | ground truth |
|---|---|---|---|
| D-2026-07821 | AR-02 · +0.087 · ESCALATE | **QD-04 · +0.552 · AUTO_APPROVE** | CARD_MEMBER ✅ |
| D-2026-07834 | NR-01 · −0.751 · AUTO_DENY | NR-01 · −0.751 · AUTO_DENY | MERCHANT ✅ |
| D-2026-07840 | BA-01 · +0.770 · AUTO_APPROVE | BA-01 · +0.770 · AUTO_APPROVE | CARD_MEMBER ✅ |
| D-2026-07852 | BA-04 · +0.385 · RME | BA-04 · +0.385 · RME | CARD_MEMBER_AFTER_PROOF ✅ |
| D-2026-07860 | FR-06 · +0.470 · ESCALATE | FR-06 · +0.470 · ESCALATE | HUMAN_REVIEW ✅ |
| D-2026-07867 | QD-03 · +0.672 · AUTO_APPROVE | QD-03 · +0.665 · AUTO_APPROVE | CARD_MEMBER ✅ |
| D-2026-07875 | SP-01 · +0.207 · RME | SP-01 · +0.207 · RME | HUMAN_REVIEW ✅ |
| D-2026-07881 | AR-02 · +0.087 · ESCALATE | **QD-01 · +0.229 · RME** | HUMAN_REVIEW ✅ |

The single remaining type error (QD-01 read as QD-04 — "damaged" vs "defective")
no longer changes the outcome, because of the alias fix in §4b.4.

### 4b.1 Classification — grounded prompt, margin confidence

`models/classification/grounded.py`. Two changes: the hypothesis template
`"The customer's complaint is about {}."`, and confidence as a top-vs-runner-up
margin instead of a 36-way softmax.

Selected on `evaluation/classification_holdout.json` — 18 hand-written cases
whose phrasing differs from both the curated cases and the 36 synthetic
templates. Variants measured on tune (8) / held-out (18):

| variant | tune type | held-out type | held-out category |
|---|---|---|---|
| DEMO DeterministicClassifier | 8/8 | **1/18** | 5/18 |
| bare labels, default template *(previous behaviour)* | 6/8 | 10/18 | 13/18 |
| keyword-expanded labels, default template | 6/8 | 8/18 | 14/18 |
| keyword labels, "complaint" template | 7/8 | 7/18 | 14/18 |
| **bare labels, "complaint" template (shipped)** | **7/8** | **12/18** | **15/18** |
| hierarchical category→type *(rejected)* | 5/8 | 9/18 | 12/18 |

Two findings worth stating plainly:

**The DEMO classifier scores 8/8 on the curated cases and 1/18 held out.** It is
a keyword matcher fitted to those eight texts. Combined with the fact that the
10,000-record synthetic corpus contains only **36 distinct description strings**
(each repeated ~278 times), the published "98.9% classification accuracy" is a
lookup-table measurement and should not be presented as a generalisation result.

**A hierarchical category-then-type classifier was built and rejected on
evidence** (9/18 vs 12/18). Hand-written category descriptions separated the six
categories worse than the flat 36-way vote did. Recorded so the negative result
is not silently repeated.

Gate calibration, n=26 (8 curated + 18 held-out), grounded backend:

| margin gate | n above | type acc above | cat acc above | n below | type acc below |
|---|---|---|---|---|---|
| 0.55 | 21 | 81% | 90% | 5 | 40% |
| **0.60 (shipped)** | **17** | **82%** | **88%** | **9** | **56%** |
| 0.65 | 12 | 83% | 83% | 14 | 64% |
| 0.70 | 8 | 88% | 88% | 18 | 67% |

Gates are now **per backend** (`configuration/decision.yaml: classification_gates`)
because the two classifiers emit confidence on different scales — applying one
constant to both is what put 8/8 real-mode cases below the gate.

### 4b.2 Stage A — CLIP reports category, abstains on identity

No CLIP similarity separates "this unit" from "a different unit of the same
kind" on the demo corpus:

| image | truth | image-to-image |
|---|---|---|
| genuine photo of the transacted laptop | same product | 0.693 |
| **a different model of headphones** | **different product** | **0.713** |
| genuine photo of the transacted desk | same product | 0.667 |
| unrelated doorstep parcel | different | 0.000 |

Minimum same-product (0.667) is *below* maximum different-product (0.713): the
gap is **−0.046**. The same holds for image-to-text (−0.056) and for the 0.6/0.4
blend (−0.040). **Moving the threshold cannot fix this** — CLIP encodes semantic
category, not instance identity, so a threshold tweak that appeared to work on
ten images would have been a fake fix.

`clip_model.verify_product` now reports the claim the evidence supports —
category consistency, threshold 0.35 on image-to-image — and returns
`instance_verified=None`. `decision._qd_product_condition` follows: for
wrong-item claims it now decides from the **SKU record** (an exact comparison:
ordered `SMS-PRO-ANC` vs shipped `SMS-LT-BLK`) and, absent one, returns a modest
signal noting that SKU or serial evidence is required. QD-03 still resolves
AUTO_APPROVE — now for an auditable reason rather than a similarity score that
does not separate.

### 4b.3 Stage B — CLIP zero-shot replaces BLIP-VQA for the numbers

BLIP-VQA-base was re-tested with its own answer probabilities read from the
logits — as favourable a test as the model allows. P(damaged) came out
**anti-correlated with truth**:

| image | truth | BLIP P(damaged) | CLIP zero-shot P(severe) |
|---|---|---|---|
| cracked laptop screen | severe | **0.343** | **0.884** |
| undamaged retail packaging | none | 0.970 | 0.086 |
| undamaged headphones | none | 0.898 | 0.052 |
| printed SKU label | n/a | 0.961 | 0.000 |
| desk, faint finish issue | ambiguous | 0.969 | 0.003 (minor 0.700) |

Not a prompting problem — BLIP-VQA-base is a VQAv2 model with a closed answer
vocabulary and damage assessment is outside its competence. CLIP zero-shot over
four classes (severe / minor / intact / **not a product-condition photograph**)
separates the quantity that drives the refund cleanly: 0.884 on the one severe
image, ≤0.087 on every other. The fourth class absorbs catalogue renders, label
close-ups and doorstep parcels, and triggers abstention.

`confidence` is now the top-vs-runner-up margin — replacing the literal 0.75
that was multiplied into the refund calculation. BLIP is retained as the second
link in the Stage B chain so a CLIP failure does not disable the stage.

### 4b.4 Evidence-requirement aliases — brittleness fix

A within-category reclassification broke the evidence checklist. QD-01 requires
`customer_damage_photo` and `merchant_packaging_qc`; QD-04 requires
`customer_photo` and `merchant_qc_record`. **These name the same real-world
artefacts** — a photo from the card member, the merchant's pre-shipment check —
but `evidence_engine.collect()` matched item names by exact string, so a case
whose evidence was physically present reported it *missing and critical*, which
blocks any auto-decision. Rahul scored +0.552, well above the +0.40 approval
line, and was still held.

`configuration/evidence_rules.yaml` now declares `item_alias_families`, and
collection matches on the family. Families are deliberately conservative:
`packaging_label` is **not** grouped with `customer_photo` (a generic photo must
not satisfy a requirement for SKU-label evidence), and `delivery_scan` is not
grouped with `delivery_confirmation` (the carrier scan is stronger proof and the
distinction carries decision weight for non-receipt claims).

Substitutions are never silent: a satisfied requirement records `satisfied_by`
and a human-readable `alias_note`, so the analyst and the audit trail both see
what actually met it. Three regression tests guard the behaviour, including one
that asserts the families do **not** over-match.

This also corrects an earlier claim in this document that within-category type
errors were harmless. They are not, when the evidence matrix is keyed to exact
type codes.

### 4b.5 Reference photographs excluded from damage scoring

The pipeline was running damage assessment on `product_listing` — the merchant's
catalogue image, i.e. what the product is *supposed* to look like. It is not
evidence of the condition anything arrived in. Measured across the demo corpus,
all three catalogue renders were misclassified and the desk render came back
**"badly damaged" at 0.70**, feeding noise into a refund calculation.

Damage assessment across the corpus, split by role:

```
evidence photographs   5/7 correct   (cracked screen: severity 0.80, confidence 0.93)
reference photographs  0/3 correct   <- now skipped entirely
```

The listing image is still used as the Stage A comparison target; it is simply
no longer asked about its own condition.

### 4b.4 Honest limits on these numbers

- 8 curated + 18 held-out cases. The held-out set was written by this
  workstream; it tests phrasing robustness, not real-world distribution.
- Stage A/B thresholds are calibrated on **10 demo images**. Weakly supported;
  re-derive against the reference corpus (Phase 1).
- Stage B is a hand-written zero-shot prompt classifier, not a trained one. The
  next step replaces the class prompts with k-NN over a labelled corpus, which
  also yields per-prediction exemplar citations an analyst can inspect.
- D-2026-07821 is typed QD-04 ("defective") rather than QD-01 ("damaged"). The
  outcome is correct and the alias fix means the checklist still resolves, but
  the label is wrong and a cracked screen is damage, not a defect.
- Damage assessment is 5/7 on evidence photographs from a corpus of seven. That
  is an existence proof, not an accuracy figure.
- The classifier was selected on 18 held-out sentences written by this
  workstream. The next validation should use real complaint narratives.

## 4c. Retrieval over real rule sources — shipped

`reasoning.py` previously chose a rule id from a six-entry hard-coded dict and
read its text from eight hand-written sentences. It was documented as "RAG",
including in the submitted technical design. It now queries a corpus fetched
from primary sources.

### What is in the corpus

| source | publisher | pages | chunks | authority |
|---|---|---|---|---|
| Merchant Regulations – International, April 2026 | American Express | 136 | 182 | primary |
| Merchant Operating Guide (OptBlue) | American Express | 120 | 180 | primary |
| Merchant Reference Guide – U.S., October 2020 | American Express | 56 | 91 | primary (superseded) |
| Master Direction – Credit Card and Debit Card, 2022 | Reserve Bank of India | 26 | 41 | primary |

**494 chunks, 403 promoted to active.** Amex publishes twice a year (April and
October), which makes point-in-time retrieval concrete rather than theoretical.

### Design decisions worth defending

**Storage.** `scripts/fetch_rules.py` records the source URL, the SHA-256 of the
retrieved bytes, and the fetch timestamp, then stores extracted *chunks*. The
PDFs are not committed — publicly published is not the same as ours to
redistribute, and a hash plus a URL is enough to reproduce and verify.
`corpus/rules/` is git-ignored.

**Chunking on structure, not length.** Splitting legal text every N characters
severs an obligation from its condition and destroys the citation path. The
chunker splits on the document's own hierarchy (numbered sections, named reason-code
tables), drops table-of-contents pages, and attaches a checkable citation:

> *Merchant Regulations – International, April 2026, Table 5-14 Goods/Services
> damaged or defective (ISO 4553 / C32) (p. 49)*

**Hybrid retrieval.** Dense embeddings blur the tokens that matter here — `C08`,
`A01`, `ISO 4554`, `30 days`. BM25 finds those and misses paraphrase; embeddings
do the reverse. Both run, fused with Reciprocal Rank Fusion.

**Point-in-time, not "now".** Retrieval filters on the **transaction** date.
Citing the April 2026 edition against a 2021 transaction would be wrong in a way
nobody would notice. `as_of` comes from `txn_ts`.

**Quote, never paraphrase.** The retrieved passage is carried verbatim with its
citation. "Within two complete billing cycles but no later than 90 days" cannot
be summarised safely.

**Governance.** Fetched sources land as `status: staging` and are invisible to
the decision path until promoted. Scraped text must not flow into a money
decision unreviewed.

**Fallback preserved.** No index, or nothing promoted → retrieval returns
nothing and the synthetic KB is used, with the explanation saying so explicitly.
The offline guarantee is intact; all 49 tests pass with no corpus present.

### The corpus immediately found errors in our own configuration

`scripts/reconcile_reason_codes.py` checks `rules_kb.yaml` against the
authoritative table extracted from the Amex regulations.

| our KB says | the primary source says |
|---|---|
| `AMEX-C08` = Credit not processed | **C08 = Goods/Services not received or only partially received** (ISO 4554). Credit not processed is **C02** (ISO 4513). |
| `AMEX-C33` = Merchandise not as described | **C31** = Goods/Services not as described (ISO 4553) |
| `AMEX-F10` = No card member authorization | **F10 = Missing imprint** (ISO 4527) |
| `AMEX-D11`, `AMEX-D24`, `AMEX-S21` | no `D-` or `S-` prefix appears in the extracted table |
| `AMEX-C32` = Merchandise condition on arrival | **C32 = Goods/Services damaged or defective** (ISO 4553) — substantively correct |

**Caveat, stated in the tool's own output:** the parser recognises the two
table-title formats in this edition and extracts ~14 codes; published summaries
describe ~34. A `NOT FOUND` therefore means *not extracted by this parser*,
which is weaker than a `MISMATCH`, where both meanings were read from the
document. `C08`/`C02` is a confirmed direct contradiction — both codes were
extracted and both meanings are unambiguous.

Separately, `network_mapping.yaml`'s numeric codes appear to be **ISO** codes,
not Amex letter codes, and the two schemes coexist in the source (`ISO 4553 /
C32`). On the sample checked they line up correctly.

None of these corrections have been applied. Changing them alters the demo
narrative, so it is a team decision, and the right next step is to confirm them
with the AMEX mentor against the primary document.

## 5. Architecture — three indices

| Index | Content | Query | Consumed by |
|---|---|---|---|
| **A · Visual evidence** | CLIP embeddings of labelled damage reference images | card member's photo | Stage 05 — calibration, k-NN severity, confidence, visual citations, near-duplicate detection |
| **B · Policy & rules** | text embeddings of chunked `rules_kb.yaml` + merchant policies | dispute type + claim + facts | Stage 09 — retrieved rule citations with scores |
| **C · Case text** | embeddings of labelled dispute descriptions (10k synthetic + curated) | this dispute's description | Stage 01 — retrieval-augmented classification (closes D7); Stage 09 — outcome-consistency check (advisory) |

Index C does double duty. Zero-shot entailment against 36 label *strings* is
what produced the QD-01 → AR-02 error: the label text "Amount differs from
authorization" attracts any description mentioning an amount. Retrieving the k
nearest **labelled descriptions** and voting removes the dependence on label
phrasing entirely, and yields a calibrated confidence (neighbour agreement)
rather than a 36-way softmax that is structurally incapable of clearing a 0.65
gate. The dataset for this already exists in the repository — `generate_synthetic.py`
builds 10,000 labelled disputes.

Index C must be `Actor`-scoped or return anonymised aggregates only: retrieval
bypasses SQL, so an unscoped precedent search would tunnel straight through the
role-based access control in `services/access.py`.

### 5.1 Module layout (all new files — no conflict with parallel work)

```
backend/app/rag/
  store.py         VectorStore: .npz persistence, cosine top-k (numpy only)
  embedder.py      CLIP image/text embedding; reuses the loaded vision model
  factory.py       get_visual_retriever() / get_policy_retriever() + mocks + rag_info()
  retrievers.py    VisualEvidenceRetriever · PolicyRetriever · PrecedentRetriever
  calibration.py   builds/loads threshold calibration from the corpus
  grounding.py     fuse(clip_out, blip_out, retrieval) -> GroundedAssessment
  verifier.py      numeric-span + entailment check over generated prose
corpus/damage_reference/   images/ + manifest.jsonl
corpus/policies/           chunked rule and policy text
data/rag_index/            *.npz + calibration.json
scripts/build_corpus.py    download + filter + label + stratify
scripts/build_rag_index.py embed corpus -> index
scripts/pressure_test.py   adversarial evaluation
```

Follows the existing factory idiom in `models/vision/factory.py`: try the real
component, fall back to a deterministic mock on any failure, and report which
one actually loaded. The offline-first guarantee is preserved — with no corpus
present the system runs exactly as it does today.

### 5.2 Contract stability

`ProductVerification` and `DamageAssessment` (`models/vision/base.py`) are the
interface every downstream consumer reads. **Fields are added, never renamed or
removed.** New payload lands under a single additive `grounding` key on the
`analyse_image` result.

## 6. Reference corpus

**Source:** `JoyCN/ai-generated-ecommerce-images` (Hugging Face) — 6,031
AI-generated e-commerce after-sales images, 6.67 GB, **CC0 1.0**, with per-image
caption annotations. Twelve categories, of which these map onto the taxonomy:

| Dataset category | Internal type |
|---|---|
| damaged electronics, cracked phone screens, product damage | QD-01 |
| package damage | QD-01 / NR |
| incorrect items | QD-03 |
| missing components | QD-02 |
| apparel defects | QD-02 |
| logistics screenshots | NR-01 |

**Why this source:** CC0 removes licensing risk; images are wholly synthetic, so
there is no real-person or real-merchant exposure — consistent with the
project's existing "100% synthetic data" posture; and the caption annotations
give a labelling signal without manual work.

**Stated honestly:** a synthetic reference corpus calibrates and demonstrates
the mechanism. It does not license accuracy claims on real disputes. Production
would rebuild the same index over a labelled corpus of real settled claims under
the identical manifest schema.

**Manifest schema** (`corpus/damage_reference/manifest.jsonl`, one object per line):

```json
{"id": "REF-LT-0043", "file": "images/REF-LT-0043.jpg",
 "product_class": "laptop", "severity": "severe",
 "damage_type": "cracked_display", "internal_type": "QD-01",
 "provenance": "JoyCN/ai-generated-ecommerce-images", "license": "CC0-1.0",
 "is_synthetic": true, "split": "index"}
```

`split` is `index` or `heldout`; held-out rows are never embedded into the
served index and are used only by the pressure test.

## 7. Compute: inference only, no training

This design requires **no fine-tuning and no backpropagation.** Building the
index is a single forward pass per image through a frozen CLIP encoder; a query
is one forward pass plus a dot product against a matrix of a few thousand rows.

| Step | Work | Cost on Apple M5 Pro / 24 GB (MPS) |
|---|---|---|
| Download corpus subset | network | one-off, minutes |
| Embed 1,500 images | 1,500 forward passes, CLIP ViT-L/14 | a few minutes |
| Index size | 1,500 × 768 float32 | ≈ 4.6 MB |
| Query at request time | 1 forward pass + matmul | milliseconds |

No GPU cloud is required. Colab would only be worth it for genuine fine-tuning,
which this design deliberately avoids — a frozen encoder plus a labelled index
is more auditable than fine-tuned weights, because every prediction can be
traced to specific retrieved exemplars a human can look at.

## 8. Work breakdown

Each step is atomic, independently testable, and states its own acceptance
criterion. Steps marked ★ are the minimum viable grounding path.

### Phase 0 — Baseline (prerequisite for every results claim)

| Step | Action | Acceptance |
|---|---|---|
| 0.1 | Reconcile codebases: `amex_final.zip` is ahead of `origin/main` (adds `services/auth.py`, `routers/auth.py`, `config.asset_fs_path`, `Login.tsx`). Sync it in, branch from there. | `git log` shows the sync; `git status` clean |
| 0.2 ★ | Create venv, install `transformers` | `import transformers` succeeds |
| 0.3 | Run the existing suite | 71/71 pass |
| 0.4 ★ | `baseline_compare.py run --mode demo` | ✅ done — recorded in §3 |
| 0.5 ★ | `baseline_compare.py run --mode real` (downloads ≈5 GB of weights once) | JSON written; stage A/B both report `real` |
| 0.6 ★ | `baseline_compare.py compare demo real` | Δscore table produced; §3 REAL row filled |
| 0.7 | Fix D4 (dead Stage A/B branch) — either gate Stage B or correct the docstring | vision tests still pass |

### Phase 1 — Corpus

| Step | Action | Acceptance |
|---|---|---|
| 1.1 | `scripts/build_corpus.py`: stream the HF dataset, keep only mapped categories | download completes without materialising 6.67 GB |
| 1.2 | Derive `severity` from captions via a keyword ladder; hand-verify a 50-image sample | labelling agreement ≥ 90% on the sample |
| 1.3 | Stratified selection: ~1,200 index + ~300 held-out, balanced across class × severity | `manifest.jsonl` validates against §6 schema |
| 1.4 | Record provenance and license per row | every row carries `provenance` + `license` |

### Phase 2 — Index

| Step | Action | Acceptance |
|---|---|---|
| 2.1 | `rag/store.py` — `VectorStore.add/save/load/topk` | unit test: known vectors return known neighbours |
| 2.2 | `rag/embedder.py` — CLIP embedding, device auto-select (cuda → mps → cpu) | embeds a demo asset, returns L2-normalised 768-d |
| 2.3 | `scripts/build_rag_index.py` | `data/rag_index/visual.npz` written |
| 2.4 | `rag/factory.py` + `rag_info()` + deterministic mock | with the index absent, pipeline behaviour is byte-identical to today |

### Phase 2b — Classification grounding (closes D0, D7) ★

The largest measured defect, and cheap: the labelled corpus already exists.

| Step | Action | Acceptance |
|---|---|---|
| 2b.1 | Embed the 10k synthetic dispute descriptions (text encoder) into Index C | `data/rag_index/cases.npz` written |
| 2b.2 | `RetrievalClassifier`: k-NN vote over neighbour labels; confidence = neighbour agreement | D-2026-07821 classifies QD-01, not AR-02 |
| 2b.3 | Register it in `models/classification/factory.py` behind the existing fallback idiom | with no index present, behaviour is unchanged |
| 2b.4 | Recalibrate `classification_confidence_gate` per backend from the measured distribution; record `n` and date | 0/8 curated cases below gate in REAL mode |
| 2b.5 | Re-run `baseline_compare` | type agreement 8/8 |

### Phase 3 — Calibration (closes D1) ★

| Step | Action | Acceptance |
|---|---|---|
| 3.1 | `rag/calibration.py` — same-class vs cross-class similarity distributions over the index | histograms written to `evaluation/` |
| 3.2 | Choose τ at a stated false-match rate; persist to `calibration.json` with `n` and the FPR | file records τ, n, FPR, date |
| 3.3 | `clip_model.verify_product` reads τ from calibration, keeps 0.70 as fallback | REAL-mode Rahul now yields `match=True` |
| 3.4 | Surface τ and its provenance in the evidence viewer | UI shows the calibrated threshold, not a magic number |

### Phase 4 — Grounded severity and honest confidence (closes D2, D3) ★

| Step | Action | Acceptance |
|---|---|---|
| 4.1 | `VisualEvidenceRetriever.query(image, k)` → exemplars + cosines | returns k rows with labels |
| 4.2 | Similarity-weighted severity vote + entropy-based abstention | disagreeing neighbours ⇒ `severity=None` |
| 4.3 | `grounding.fuse()` — combine VLM and retrieval; `confidence` = f(agreement), never a constant | no literal `0.75` remains on the numeric path |
| 4.4 | Wire into `vision_engine.analyse_image` under a `grounding` key | existing keys unchanged; vision tests pass |
| 4.5 | Abstention → `damaged=None` | decision routes via the existing `0.33` inconclusive path to a human |
| 4.6 | Re-run `baseline_compare` REAL | REAL actions match DEMO actions on all 8 curated cases |

### Phase 5 — Visual citations (the demo moment)

| Step | Action | Acceptance |
|---|---|---|
| 5.1 | Return exemplar id, thumbnail URL, cosine, label in `grounding` | present in the SSE stage payload |
| 5.2 | Serve corpus thumbnails from a static mount | thumbnails load in the browser |
| 5.3 | Render neighbours beside the evidence image in `components/viewer.tsx` | analyst sees "nearest exemplars" with scores |

### Phase 6 — Recycled-evidence detection

| Step | Action | Acceptance |
|---|---|---|
| 6.1 | Near-duplicate check (cosine > 0.98) against corpus and prior case evidence | detects a deliberately re-uploaded image |
| 6.2 | New advisory signal in `engines/integrity.py` | `test_integrity.py` still proves integrity can never deny |

### Phase 7 — Policy RAG (closes D6)

| Step | Action | Acceptance |
|---|---|---|
| 7.1 | Chunk `rules_kb.yaml` + merchant policies into `corpus/policies/` | chunks carry stable source ids |
| 7.2 | Text index + `PolicyRetriever` | top-k returns the expected rule for each curated case |
| 7.3 | `reasoning.rule_citation` retrieves; `CATEGORY_RULE` becomes the fallback | existing reasoning tests pass unchanged |
| 7.4 | Add `citations[]` (source id, chunk, score) to the explanation payload | every explanation carries ≥1 scored citation |
| 7.5 | Render citations in the UI | analyst can click through to the cited text |

### Phase 8 — Precedent consistency *(optional)*
### Phase 9 — LLM narration behind a verifier *(optional; cut first)*

Generation may only rephrase the emitted `facts` array. `rag/verifier.py`
rejects any output containing a number absent from the facts, falling back to
the existing template. This yields a demonstrable mechanism, not a promise.

### Phase 10 — Pressure test and reporting

| Step | Action | Acceptance |
|---|---|---|
| 10.1 | Adversarial set: recycled stock photo · same product different severity · wrong product · pre-existing damage · low-light/blurred · screenshot-of-photo · AI-generated damage | ≥ 20 cases per condition from the held-out split |
| 10.2 | `scripts/pressure_test.py` — severity MAE, mismatch AUC, abstention rate, auto-decision precision | JSON + charts written to `evaluation/` |
| 10.3 | Three-arm comparison: VLM-only vs. retrieval-only vs. fused | table + chart |
| 10.4 | Fold results into this document; rebuild the PDF | `scripts/build_docs_pdf.py` succeeds |

The headline metric is not accuracy. It is **behaviour under uncertainty**: when
the system is wrong, does it escalate rather than guess? The escalation-first
design is the product claim, and the pressure test is what substantiates it.

## 9. Risks and honest limitations

- A synthetic reference corpus calibrates the mechanism; it does not license
  accuracy claims on real disputes.
- ~1,200 reference images is adequate for threshold calibration and k-NN
  severity, not for a published accuracy figure. Stated as such.
- Retrieval bypasses SQL: any cross-case index must be `Actor`-scoped or
  aggregate-only, or it defeats the role-based access control.
- k-NN severity inherits the label noise of the caption-derived labels; the
  50-image manual audit in Step 1.2 bounds it.
- Threshold calibration is corpus-dependent and must be rebuilt whenever the
  corpus changes. `calibration.json` records `n` and the date for exactly this
  reason.
