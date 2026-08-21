# Features

Format per feature: what / why / who / input / backend processing / output / UI location / demo scenario.

## 1. Live AI Resolution Pipeline (the wow feature)
- **What:** one click executes the real 10-stage pipeline and streams stage results.
- **Why:** proves the workflow end-to-end, not a mock animation.
- **Who:** analyst / demo presenter.
- **Input:** case id.
- **Backend:** `services/pipeline.py` runs engines sequentially; each stage persists state + audit, then emits an SSE event.
- **Output:** stage events + final `{action, score, confidence, refund}`.
- **UI:** Demo page & analyst workspace → **RUN AI RESOLUTION** overlay.
- **Demo:** Rahul (primary), all 8 scenarios.

## 2. Zero-shot Classification with dropdown validation
- **What:** free text → internal taxonomy type + confidence; validates the cardholder's dropdown.
- **Why:** consistent machine-readable understanding; catches dropdown/text mismatch.
- **Who:** system (Layer 1).
- **Input:** description + dropdown.
- **Backend:** spaCy preprocess → BART-MNLI (real) or DeterministicClassifier (demo); gate 0.65.
- **Output:** `{type_code, confidence, ranked, mismatch_note, mode}`.
- **UI:** workspace left panel “Classification”.
- **Demo:** Rahul (QD-01 validated), Sara (QD-03).

## 3. Network reason-code mapping
- **What:** internal type → Amex reason code via supplied authoritative mapping.
- **Why:** network rules differ; mapping is configuration, not code.
- **Backend:** `engines/network_mapping.py` (variant normalization + selector).
- **Output:** reason code + label + notes; visible in pipeline stage 02.
- **Demo:** Rahul → 4553; Fraud → 4530.

## 4. Evidence requirement matrix + collection + completeness
- **What:** per-type required evidence; available/missing tracking; completeness %.
- **Why:** decisions must state what's missing; RME outcomes cite specific items.
- **Backend:** `configuration/evidence_rules.yaml` + `engines/evidence_engine.py`.
- **UI:** gallery shows missing items as dashed tiles; stage 04 detail.
- **Demo:** Rahul (merchant QC missing → 83%), Aditi (check-in record missing).

## 5. Interactive evidence gallery & viewer
- **What:** clickable tiles → modal with zoom, metadata, verification, AI analysis, strength.
- **Why:** jurors/analysts inspect evidence like a real case file.
- **Input:** evidence row (image/document/structured).
- **Output:** Stage A/B results with REAL/DEMO badge, strength band.
- **Demo:** Rahul's cracked-screen photo (similarity 0.82, SEVERE, 0.78 STRONG).

## 6. Computer-vision image pipeline (Stage A + Stage B)
- **What:** product verification (CLIP-style dual similarity, thr 0.70) then damage VQA.
- **Why:** catches wrong/irrelevant uploads before damage assessment; explainable.
- **Demo:** Sara (mismatch 0.41 < 0.70), Rahul (verified + severe damage).

## 7. Independent evidence scoring
- **What:** relevance/reliability/strength/band per item, deterministic anchors.
- **Why:** auditable weighing; both parties see the same grades.
- **Demo:** signed delivery 0.90 STRONG; statement 0.40; screenshot 0.35 WEAK.

## 8. Dispute Integrity Engine (advisory)
- **What:** behavioural signals → suspicion score + review flag, separate from evidence.
- **Why:** fraud signal ≠ automatic denial; friendly-fraud routed to humans.
- **UI:** right panel integrity card; pipeline stage 07.
- **Demo:** Kabir (flag 0.52 → human review despite +0.47 evidence lean).

## 9. Fair-weighted decision engine
- **What:** category weights × dimension signals → score ∈ [−1,+1]; configurable bands.
- **Why:** transparent, tunable, five honest outcomes.
- **Demo:** five different outcome types across the 8 cases.

## 10. Burden of proof panel
- **What:** who must prove what, what discharges it, default if not met.
- **Demo:** Rahul — merchant must show undamaged shipment; QC missing → leans card member.

## 11. Rule-grounded explanation
- **What:** constrained NLG + RAG citations (AMEX-C32/D11/D24/C08/F10/S21/FAIR-01/02).
- **Why:** both parties read identical reasoning; nothing invented.
- **UI:** right panel + per-fact chips.

## 12. Counterfactual fairness check
- **What:** attribute-swap rerun proving decision invariance.
- **UI:** analyst right panel button → original vs counterfactual + verdict.
- **Demo:** Rahul (✓ invariant).

## 13. Merchant representment with live recalculation
- **What:** statement + evidence upload → backend re-scores and re-decides.
- **Response window:** each open case shows a computed deadline (filed + 14 days)
  with days remaining, colour-coded (red ≤ 3d, amber ≤ 7d). No response before
  the deadline defaults the outcome toward the card member.
- **Demo:** ElectroMart adds QC → AUTO-APPROVE becomes REQUEST MORE EVIDENCE.

## 14. Analyst override with mandatory reason + feedback loop
- **What:** accept/modify/override/require-more/escalate; reason enforced; AI vs analyst stored.
- **Demo:** override any case; audit shows before/after; feedback table grows.

## 15. Audit trail
- **What:** actor/action/timestamp/before/after/reason for every material event.
- **Demo:** scroll the trail after a full run — every stage + merchant + analyst events.

## 16. Operations command center
- **What:** KPIs + charts over the 10k synthetic dataset (clearly labelled synthetic).
- **Charts:** filed-vs-auto trend, resolution distribution (5 outcomes), dispute
  categories, **evidence completeness**, **integrity suspicion histogram**,
  confidence distribution, plus a live **feedback-loop table** (AI vs analyst).
- **UI:** `/analyst` landing.

## 17. Three role-based portals
- **What:** same decision, three presentations (simple / actionable / full-control).
- **Demo:** walk Card Member → Merchant → Analyst on the same case.

## 18. Dispute intake API
- **What:** create a new dispute end-to-end (used by E2E; could back a filing form).
- **Demo:** `scripts/run_e2e.py` step 1.
