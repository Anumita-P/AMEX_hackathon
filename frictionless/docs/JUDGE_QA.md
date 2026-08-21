# Judge Q&A — Prepared Answers

> Positioning line to repeat: *"We built an evidence orchestration and explainable
> decision-support system that automates clear cases while escalating uncertainty.
> ML for understanding, rules for deciding, humans for uncertainty."*

**1. Why AI at all?**
The bottleneck is understanding: reading unstructured claims, matching them to
the right taxonomy/evidence, and grading image evidence. AI compresses those
steps from days to seconds. The decision itself stays rule-based and auditable.

**2. Why not just rules?**
Rules can't read free text or photographs. Zero-shot classification and vision
models convert unstructured input into structured facts — then rules take over.
Rules alone would need a human for every intake.

**3. Why not just an LLM?**
An LLM deciding chargebacks is unauditable and hallucinates. Our LLM-family
models only *understand*; a deterministic engine *decides*; explanations are
template-grounded on emitted facts ("model on a leash"). You can diff any
decision to its evidence and rule citations.

**4. How do you prevent hallucination?**
Constrained NLG: the reasoning layer may only rephrase structured facts
(evidence, weights, rule citations) — it cannot add facts. There is no free
generation anywhere in the decision path.

**5. How is fairness ensured?**
Burden-of-proof disclosure on every case; demographic blindness (no name/age/
gender/ethnicity/card-tier features); merchant history capped at ~10% and only
breaks near-ties; integrity advisory-only; escalation band for uncertainty;
on-demand counterfactual check proving attribute invariance.

**6. How does the system handle fraud?**
A dedicated Dispute Integrity Engine scores behavioural signals (frequency,
timing, device/location, merchant rate) separately from evidence. It can force
human review — it can **never** auto-deny. See Kabir's case: +0.47 evidence lean
but flag 0.52 → ESCALATE, not approve, not deny.

**7. Why separate integrity from evidence?**
Conflating them punishes genuine victims with suspicious patterns. Separation
lets evidence decide merit while behaviour only routes to humans — the single
most important responsible-AI design choice in the system.

**8. What happens when evidence conflicts?**
The weighted score lands near zero → the case falls in the escalation band or
REQUEST-MORE-EVIDENCE. Aditi's hotel case demonstrates conflicting records →
no forced binary outcome.

**9. What happens when network rules change?**
One YAML row. Evidence requirements, thresholds, weights and reason-code
mappings are all configuration. No code change, no redeploy of logic.

**10. How do you scale?**
Each dispute is an independent pipeline (embarrassingly parallel). Production:
Kafka partitioning for 10K+ concurrent pipelines, stateless workers, PostgreSQL
+ Neo4j cluster, GPU auto-scaling for vision. Decision math is ~ms on CPU.

**11. Why use a knowledge graph?**
Relationship signals — customer↔merchant dispute history, device rings,
merchant behaviour across disputes — are graph queries. In the prototype these
are relational integrity signals behind the same interface; Neo4j is the
production target.

**12. Why BART-MNLI?**
Zero-shot entailment over our 36 labels needs no dispute training data (we have
none), runs locally, and is fine-tunable later on historical data (projected
~80% → 95%+). It outputs calibrated confidence for the 0.65 gate.

**13. Why CLIP?**
Cross-modal matching answers "is this photo actually the disputed product?"
using both image-to-image (60%) and image-to-text (40%) similarity with a 0.70
threshold — catching stock photos, wrong products, misleading uploads.

**14. Why BLIP VQA Base (and why not BLIP-2)?**
VQA gives structured, describable findings: is it damaged, what damage, which
severity, is it the right product type. Those feed scoring with confidence —
far more explainable than a black-box damage classifier. We use
`Salesforce/blip-vqa-base` (~0.5 GB fp16) because the earlier BLIP-2 OPT-2.7B
(~5.4 GB+) cannot fit the 4 GB demo GPU; blip-vqa-base is purpose-built for VQA
and runs real inference on the laptop (with a DEMO fallback if it can't load).

**15. What is real vs synthetic?**
Everything that runs is real code on synthetic data. Models: BART/CLIP/BLIP VQA Base
activate with AI_MODE=real when installed; in this environment they run as
labelled DEMO inference. No Amex/Visa/cloud dependency anywhere.

**16. How would this integrate with Amex?**
As a decision-support service beside existing dispute workflows: intake API from
the card-member channel, evidence adapters to carrier/merchant/network systems,
reason-code output to chargeback processing, analyst UI for the ops floor.
Human approval gates stay exactly where Amex wants them.

**17. How would this work in production?**
PostgreSQL + Neo4j + Kafka; fine-tuned classifier; GPU vision pool; config
governance for rules/thresholds; monitoring for drift and fairness; QA sampling
of auto-decisions; staged rollout by dispute category with kill-switch per band.

**18. What happens when the model is uncertain?**
Three explicit mechanisms: classification below 0.65 → human classification;
score in −0.25…+0.20 or missing critical evidence → escalate/request; integrity
flag ≥ 0.50 → human review. Rohan's case (+0.12, ~50% confidence) shows the
system saying "I don't know yet" — by design.

**19. How do you prevent malicious evidence uploads?**
Stage A verification rejects irrelevant/stock/mismatched images before damage
assessment; verification status and source feed reliability; integrity watches
for pattern abuse; critical decisions require multi-source corroboration;
uploads would be scanned/hash-checked in production.

**20. How would you measure success?**
Cycle time (weeks → <1h for clear cases), cost per dispute ($25-40 → $3-5),
auto-resolution rate with **direction precision ≥ 97%** (our synthetic result),
escalation quality, override rate trend, and parity of satisfaction across card
members and merchants — with fairness dashboards watching every metric.
