#!/usr/bin/env python3
"""Speaker notes for both decks — what each panel shows, and what it proves.

Run after building either deck. Notes live in the PowerPoint notes pane, so
they are there in presenter view and printed handouts, and nothing on the slide
itself changes.

    python scripts/build_summary_deck.py && python scripts/build_review_deck.py
    python scripts/add_speaker_notes.py
"""
from pathlib import Path

from pptx import Presentation

ROOT = Path(__file__).resolve().parents[1]

SUMMARY = ROOT / "docs" / "Frictionless_Delivery_Summary.pptx"
REVIEW = ROOT / "docs" / "Frictionless_Technical_Review.pptx"

SUMMARY_NOTES = [
# ---------------------------------------------------------------- slide 1
"""SLIDE 1 — THE PIPELINE, AND WHAT IS COUNTED

The twelve boxes are the real stages, read out of services/pipeline.py. Cyan
numbers are model-driven, amber are rule-driven, green are the acting stages.
Walk left to right, top row then bottom row.

THE FOUR PANELS ALONG THE BOTTOM

1. 209 TESTS - SCALE.
   The breakdown is by what each suite guards, not by file. Say: "the largest
   suite is deadline outcomes, because a missed deadline decides a case without
   anybody looking at it, and that is the most dangerous thing the system does."
   The scale figures underneath: 42 dispute types, 12,481 labelled photographs
   (9,959 train / 2,522 validation), 403 of 494 rulebook passages active, 840
   held-out images for Stage A.

2. REASON CODES.
   Internal type on the left, published Amex code on the right. The point to
   make: two internal types can share one network code - QD-01 damaged and
   QD-03 wrong item are both 4553 - because the network only needs to route the
   money, while we need to know what evidence to ask for. That is why there are
   42 internal types and about 20 codes.

3. HOW EVIDENCE IS WEIGHED, BY FAMILY.
   One row per dispute family. Each row sums to 1.00. Say: "a non-receipt
   dispute weights delivery proof at 0.35; a damaged-goods dispute weights
   product condition at 0.30 - the same evidence is worth different amounts
   depending on what is being disputed, which is the whole reason there is a
   table rather than one formula."

4. THE WORKED EXAMPLE - the two charts on the right. This is the one to spend
   time on, because every number reconstructs exactly.

   LEFT CHART, "Score: signal x weight".
   One bar per dimension. Read the annotation on any bar as "the evidence in
   this dimension scored 0.49 out of 1, its weight for this family is 0.30, so
   it contributes 0.146 to the final score".
     product condition       0.49 x 0.30 = 0.146
     return policy           0.60 x 0.20 = 0.120
     customer evidence       0.51 x 0.20 = 0.101
     merchant documentation  0.17 x 0.20 = 0.035
     delivery proof          0.20 x 0.10 = 0.020
     TOTAL                                 +0.421
   The approve threshold is +0.40, so this is AUTO_APPROVE.
   The sentence that wins the room: "the merchant loses on 0.035 out of a
   possible 0.20 - they had no pre-shipment QC record. The photograph does not
   need to be overwhelming. The merchant needs to fail their burden while the
   customer's evidence holds up."
   If asked where 0.49 came from: strength = 0.18 + 0.40 x similarity + 0.35 x
   severity x confidence. 0.18 is a floor for a photo that exists and passed the
   gate; similarity is Stage A; severity x confidence is Stage B multiplied, so
   severe-but-unsure and minor-but-certain both land low.

   RIGHT CHART, "Confidence: a separate blend".
   Four components, each shown as value x weight:
     evidence completeness   1.00 x 0.30 = 0.300
     score strength          0.68 x 0.26 = 0.177   (0.421 / 0.62, capped at 1)
     classification conf.    0.95 x 0.24 = 0.228   (0.97, capped at 0.95)
     integrity               0.91 x 0.14 = 0.127   (1 - suspicion 0.09)
     TOTAL                                 0.832
   The key line: "the score says WHICH WAY. Confidence says whether we should be
   deciding at all. They are deliberately separate, and confidence never
   multiplies the refund - a 62% approval and a 95% approval both pay the full
   amount. Confidence only routes the case."

   Anticipated question: "why cap classification at 0.95?" Because a model that
   reports 0.99 is not more trustworthy than one reporting 0.95, and letting it
   claim so would let one confident model carry a whole case.""",

# ---------------------------------------------------------------- slide 2
"""SLIDE 2 — WHAT THE MODELS DO TODAY

Twelve panels in three rows. Every panel carries MEASURED or PROJECTED. Say
that first: "measured means counted from the system when this deck was built;
projected means an estimate, and the panel says what it rests on."

ROW 1 — CAPABILITY (all MEASURED)

1. "Stage A - product verification", 840 held-out images.
   Four bars: argmax 96.7, single threshold 92.4, true accept 95.8, false accept
   8.8. The narrative: "our original proposal said threshold the cosine
   similarity at 0.70. When we measured it, correct products score between 0.13
   and 0.30 - a 0.70 threshold would have rejected everything. And no single cut
   works, because the right-answer and wrong-answer distributions overlap.
   Asking which class fits BEST instead of whether one clears a bar took us from
   92.4% to 96.7%." This is a case of measurement correcting the design.

2. "Stage B - damage head, held-out", 2,522 validation images.
   Grey is the previous head, green the current one. 90.5 to 96.6 on
   damaged/intact, 80.1 to 85.6 on 3-class severity, Brier 7.1 down to 2.5
   (lower is better - it measures whether the probabilities are honest, not just
   whether the answer is right). Same architecture both times. The line to say:
   "we did not change the model. We fixed the corpus - the old one had only
   damaged goods, so it could recognise damage but never its absence. The
   biggest gains available here are data gains, not architecture gains."

3. "Document reading under degradation", 12 receipts with known field values,
   degraded four ways to mimic phone photographs.
   Four lines: amount, auth code, SKU, any text. All hold at 100% through
   moderate. At heavy, amount falls to 42% and SKU to 33% - but "any text" stays
   at 100%. That gap is the whole point: "the reader still returns something
   when it can no longer read reliably. That is why there is an abstention gate
   at 0.93 confidence - below it the system asks for a clearer photograph
   instead of answering. The reader is not what prevents a wrong answer. The
   gate is."

4. "Verdicts on real uploaded files".
   Small counts, deliberately. 23 genuine CLIP runs and 28 document reads on
   files actually uploaded. Say plainly: "this is small-n. It is here because
   each one is individually inspectable, not because it is a statistic. The
   statistics are in panels 1 and 2, on held-out data."
   If asked about the big number in the database: the evidence table holds 4,914
   verification records, but 4,891 of them are fixtures written by the synthetic
   generator, marked mode=demo. We do not quote them. That distinction is on
   the slide footnote.

ROW 2 — OPERATIONS

5. "Decision mix - scraped from /metrics" (MEASURED). Real Prometheus counters
   from real runs. Auto-approve, auto-deny, more evidence, escalate. Small n -
   say so.

6. "Decision confidence - all scored disputes" (MEASURED). The histogram is over
   10,049 disputes, of which 10,000 are synthetic. The dashed line at 0.62 is
   the auto-resolve bar. Point at the mass sitting just below it and say: "the
   system prefers to ask rather than guess. That shape is intentional."

7. "Resolution time - today vs trained" (PROJECTED). Grey is today with cold
   hosted calls, cyan is a fine-tuned batched on-prem model. Read the caption:
   the grey bars are measured, the cyan ones are vendor-published latency for a
   small fine-tuned model. Be explicit that the cyan is an estimate.

8. "Time to resolve a dispute" (PROJECTED), log scale. 10-45 days manual,
   about 40 seconds today, about 5 seconds trained. The manual baseline is the
   published Amex dispute window, not our measurement. Four orders of magnitude
   is the headline, but say "projected" out loud.

ROW 3 — MONITORING AND THE MODEL TABLE

9-11. The three Grafana panels are PROJECTED SHAPE - the panels and queries ship
   in ops/grafana/dashboards and the series are real and exported, but the
   renderer plugin is not installed on this machine so the curves are drawn. The
   backend up/down panel IS measured: strict mode refuses to boot rather than
   serve a stand-in, and publishes each backend to Prometheus by name.
   If a judge wants the real thing, open http://localhost:3001 live.

12. THE MODEL TABLE on the right. Five rows: what each model does today, and
   what would make it good enough to leave alone. Do not read it out. Pick one
   row - Stage B - and say: "658 luggage images is our thinnest class. About 50k
   photographs with severity graded by real adjusters rather than scraped folder
   names should take 3-class severity from 85.6% to somewhere around 92-95%.
   That estimate extrapolates a gain we already measured once."

THE BOX AT BOTTOM LEFT — the six things that stay rules. Evidence matrix,
weights, thresholds, burden direction, deadline outcome, reason-code mapping.
"All six decide money, so each has to stay readable by the person who loses.
A backwards sign in the merchant-documents formula was caught by reading the
line. A tensor gives you no such chance."
""",
]

REVIEW_NOTES = {
7: """SLIDE 7 — VISION ON HELD-OUT DATA

Four panels, all MEASURED, all from evaluation/stage_a_eval.json and
unified_head_report.json.

PANEL 1 "Stage A - product verification", n = 840.
  softmax argmax    96.7%   - choose the best-fitting class
  raw cosine        92.4%   - balanced accuracy of a fixed threshold
  true accept       95.8%   - correct products accepted
  false accept       8.8%   - wrong products let through
Say: "the difference between the first two bars is the whole design decision."

PANEL 2 "Stage A - why argmax, not a threshold".
Two overlapping histograms: pink is the best WRONG class, purple is the TRUE
class, dashed line is the fixed 0.18 threshold. The overlap is the argument -
no vertical line separates two overlapping distributions. Be honest about the
caveat printed on the panel: the report stores only the first 200 of 840 rows
and they are all the laptop class, so this panel shows the MECHANISM, and panel
1 carries the number.

PANEL 3 "Stage B - damage head, held-out", n = 2,522 validation images.
Grey previous head, purple current. 90.5 to 96.6 binary, 80.1 to 85.6 severity,
Brier 7.1 to 2.5. Explain Brier once: "it scores whether the probabilities are
honest. A model that says 90% should be right 90% of the time. Ours got nearly
three times better at that."

PANEL 4 "Stage B - training corpus by product", 12,481 labelled images.
laptop 4,638, mixed 3,083, phone 2,226, shoe 1,876, luggage 658. Point at
luggage: "that is our thinnest class and the first place more data should go."
The split is 9,959 train / 2,522 validation, and there is no separate test set
beyond that - the reported figures ARE validation figures. Say so before you
are asked.

THE THREE CARDS BELOW give you the three sentences to land: Stage A is not a
threshold problem; Stage B improved by fixing the corpus rather than the model;
frozen features are a deliberate trade - a fine-tuned network would likely score
higher and could not be interrogated.""",

    8: """SLIDE 8 — READING: DOCUMENTS, STATEMENTS, CLASSIFICATION, TRANSFER

PANEL 1 "Document reading under degradation" (MEASURED).
12 synthesised receipts with known field values, degraded four ways. Four lines:
amount, auth_code, sku, any_text. Everything holds to moderate. At heavy,
amount 42%, sku 33%, auth 67% - but any_text stays 100%. The gap between "text
found" and "text correct" is why the abstention gate exists.

PANEL 2 "Classification - held-out probe" (MEASURED), 18 hand-written cases.
Three checkpoints, two bars each: exact type (1 of 42) and family (1 of 7).
  deberta-v3-large   16/18 exact (89%), 18/18 family (100%)
  bart-large-mnli    12/18 exact (67%), 15/18 family (83%)
  deberta-v3-base    10/18 exact (56%), 14/18 family (78%)
Two things to say. One: the phrasing was written to differ from both the curated
cases and the 36 synthetic templates, so this tests generalisation, not recall.
Two: "our original proposal named BART. We measured it and it came third. The
large deberta checkpoint is what is wired as the local fallback." That is a
proposal corrected by evidence, which is a good thing to be seen doing.
Caveat honestly: 18 cases is a small probe.

PANEL 3 "Does synthetic training transfer to real photographs?" (MEASURED),
638 real photographs.
  k-NN over the synthetic library   63.9%
  CLIP zero-shot prompting          74.6%
  trained damage head               87.8%
  dashed line: base rate            63.9%
This is the most useful negative result in the project and it is worth telling
as a story: "we built a reference library of AI-generated damage images to
explain vision decisions. Measured against real photographs it scored exactly
the base rate - it had learned nothing, because the library contained only
problem categories and no intact goods. It could recognise damage but never its
absence. We did not tune it. We demoted it to advisory context that is displayed
beside the evidence and never reaches the score, and rebuilt the corpus with
intact classes for the head that DOES feed the score."
A judge who hears a team explain their own failure clearly will trust the rest
of the numbers more.""",

    9: """SLIDE 9 — LATENCY

PANEL 1 "Measured latency per stage" (MEASURED, log scale).
Prometheus histograms, mean of sum/count. Image analysis dominates at about
760 ms; everything else is single or double-digit milliseconds. Read the caveat
aloud: most hosted-model calls in those runs were content-addressed cache hits
and several documents carried a text layer that skipped the model entirely. So
this number is true and unrepresentative at the same time.

PANEL 2 "End to end - measured against projected" (PROJECTED).
  measured today      0.8 s   - the left bar, real
  cold hosted calls   38 s    - one uncached call per model stage
  fine-tuned on-prem  4.2 s   - distilled classifier, on-prem document model
Be explicit: only the left bar is measured. The middle bar is the honest upper
bound today; the right bar is the target.

PANEL 3 "Where cases actually went" (MEASURED).
Real counters. Give the human-touch rate and immediately caveat the n: "half the
cases on this sample went to a human, and that is the system asking rather than
guessing. Twelve decisions is a live counter, not a population estimate."

THE STAGE-BY-STAGE TABLE lists each phase with its measured and projected cost
and what changes between them. If asked why documents are slow: each one is a
hosted vision call transcribing a full page - almost all of it waiting on the
network. We now read them concurrently, so four documents cost roughly what one
does.""",

    10: """SLIDE 10 — AGAINST THE TRADITIONAL WORKFLOW

Nine rows. Every row has a BASIS column saying MEASURED or PROJECTED - point at
that column early, it is what makes the table credible.

The rows that carry real weight:
  Processing time       10-45 days   vs   0.8 s measured / 38 s cold
  Classification        analyst picks from a printed guide   vs   16/18 held-out
  Retrieval             analyst recalls the clause   vs   403 passages, cited
                        with page and SHA-256
  Decision consistency  varies by analyst and by caseload   vs   same inputs
                        give the same score every run
  Fairness of silence   a non-replying party stalls the case indefinitely   vs
                        a missed window resolves, in the fair direction

Do not oversell. The three cards underneath are there to be read out:
  - none of the right-hand column is real-world accuracy; it is what the
    mechanism does on synthetic disputes and held-out sets
  - the measure that matters most is not the auto-resolution rate, it is the
    rate at which the system says "I cannot tell" when it cannot tell
  - it does not replace the analyst; every close case still lands in front of
    one, with the reading already done

If a judge presses on "82% auto-resolved" from our original proposal: we
measured about 50% on both the curated set and the live sample. The 82% assumed
70% of disputes have sufficient structured evidence, and we have not
demonstrated that. Saying so is better than defending it.""",

    12: """SLIDE 12 — ARCHITECTURE AND MONITORING

LEFT: the eight tiers, all running today. Client, App/API, Orchestrator,
Models, Retrieval, Rules, Store, Observe. Note two design choices as you go:
ownership failures return 404 rather than 403, because a 403 confirms the case
exists; and the orchestrator honestly reports durable:false, meaning a restart
loses in-flight jobs.

RIGHT, TOP: the Grafana screenshot is REAL - taken from the running board, not a
mock-up. Prometheus scrapes the app every 10 seconds; Grafana reads Prometheus.
The counts come from 13 pipeline runs driven through the API minutes before the
screenshot: 12 auto-approve, 8 escalate, 4 deny, 4 more-evidence. Small n, but
every point is a real decision. Offer to open it live at localhost:3001.
Panels visible: decisions by action, auto-resolution vs escalation, decision
score distribution, decisions by dispute type.

RIGHT, BOTTOM: prototype to production. Eight rows. The line to say: "this was
built queue-shaped and role-scoped from the start, so the production path is a
substitution of infrastructure rather than a rewrite of the pipeline."
"""
}


def apply(path: Path, notes) -> None:
    if not path.exists():
        print("missing", path)
        return
    prs = Presentation(path)
    items = (enumerate(notes, 1) if isinstance(notes, list) else notes.items())
    written = 0
    for index, text in items:
        if index > len(prs.slides):
            continue
        frame = prs.slides[index - 1].notes_slide.notes_text_frame
        frame.text = text.strip()
        written += 1
    prs.save(path)
    print(f"wrote notes on {written} slide(s) -> {path.name}")


if __name__ == "__main__":
    apply(SUMMARY, SUMMARY_NOTES)
    apply(REVIEW, REVIEW_NOTES)
