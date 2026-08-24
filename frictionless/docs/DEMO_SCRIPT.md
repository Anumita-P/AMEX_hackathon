# 5-Minute Demo Script (Grand Finale)

> One machine, one browser, fully offline. Synthetic data; DEMO-mode models
> are labelled as such in the UI badge.

## 0:00–0:30 — Analyst Dashboard
Open `/analyst`. Say:
> "Today a dispute takes 6–8 weeks and 3–5 manual handoffs. We turn that into an
> evidence-first pipeline. This command center runs over 10,000 synthetic cases:
> resolution mix, integrity flags, confidence distribution, analyst hours saved."

Point at: five outcome types in the donut, escalation rate, amount at risk.

## 0:30–1:00 — Open Rahul's case
`/demo` → **Damaged Laptop**. Show: ₹75,000 · Laptop Pro X · description.
> "The cardholder says the laptop arrived with a cracked screen."

> **Note.** Since the two-phase change, filing runs INTAKE only and the case waits
> for evidence (see SESSION_HANDOVER §6c). The walkthrough below is the analyst's
> **"Assess now (override)"** on a seeded case, which weighs it immediately. For
> the self-service story — file → both parties asked, with their own clocks →
> upload → assessment — start from the card member portal instead:
>
> 1. `rahul@example.com` → **File a dispute** → pick a charge → describe the damage
> 2. Intake runs; the screen shows what YOU owe (24h) and what the merchant owes
>    (10 days, cited to Amex Merchant Regulations 5.5c)
> 3. Upload the photo → the case still waits, because the merchant has not answered
> 4. Sign in as the merchant → submit the QC record → assessment runs on both sides
> 5. Sign in as the analyst → the case is there, already reasoned

## 1:00–2:00 — ASSESS NOW (analyst override)
Click it. Walk the live stages as they stream (real backend execution):
1. **Classification** — QD-01 (internal taxonomy, not a raw Amex code)
2. **Network Mapping** — Amex reason code 4553
3. **Evidence Mapping** — 6 requirements from config
4. **Collection** — 5/6 (merchant QC pending)
5. **Image Analysis** — product verified (similarity 0.82 ≥ 0.70), damage SEVERE
6. **Scoring** — 4 strong / 1 moderate / 1 missing
7. **Integrity** — low concern (0.09)
8. **Decision** — +0.41
9. **Explanation** — rule-grounded (AMEX-C32)
10. **Action** — AUTO-APPROVE

## 2:00–2:45 — Evidence
Click the damage photo → viewer shows AI assessment: match ✓, similarity 0.82,
severity SEVERE, strength 0.78 STRONG, **DEMO INFERENCE** badge (honest mode label).
Note the missing merchant QC tile (dashed).

## 2:45–3:20 — Decision & Why
Right panel: score gauge +0.41, confidence 81%, refund ₹75,000, contribution bars.
Expand the explanation: burden of proof on the merchant (no pre-shipment QC),
rule citation, per-dimension facts.

## 3:20–3:50 — Merchant Portal
Switch to `/merchant`. Show the response window and the evidence assessment.
Submit: *"Pre-shipment QC confirms the screen was intact."* + attach QC record.
> Watch the decision recalculate live (AUTO-APPROVE → REQUEST MORE EVIDENCE) —
> the backend genuinely re-scores and re-decides.

## 3:50–4:20 — Analyst Controls
Back to the case: run the **Counterfactual Fairness Check** (decision invariant),
show the audit trail (every stage, merchant response, recalculation logged with
actor + timestamp), and the override control with mandatory reason.

## 4:20–5:00 — The Closing Moment
Switch scenario to **Ambiguous Case** (Rohan). Run the pipeline:
> score +0.12, confidence ~50%, **ESCALATE TO ANALYST** —
> "Evidence is inconclusive. Automated resolution threshold not met."

Close with:
> "The system isn't designed to automate every decision. It automates clear cases
> and *surfaces uncertainty* when the evidence isn't strong enough.
> ML for understanding, rules for deciding, humans for uncertainty."

## If judges ask…
| Question | Show |
|---|---|
| Merchant has stronger evidence? | Item Not Received (AUTO-DENY) |
| Ambiguous evidence? | Ambiguous case (ESCALATE) |
| Suspicious behaviour? | Fraud case (integrity flag → human review, never auto-deny) |
| Wrong image uploaded? | Wrong Product (Stage A mismatch, 0.41 < 0.70) |
| Only damaged goods? | Flip through the 8 scenarios |
| Duplicate charges? | Duplicate Charge (pattern detection → AUTO-APPROVE) |

## Pre-flight checklist
- [ ] `python scripts/build_db.py --synthetic 10000` (fresh state)
- [ ] `uvicorn app.main:app` running; UI badge shows AI MODE
- [ ] Browser on `/demo`, Rahul selected, pipeline never run yet
- [ ] Airplane mode test passed (offline-first)
