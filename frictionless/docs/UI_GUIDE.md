# Frictionless — UI Guide (Part 5)

All screenshots are **real captures** of the running application (post role-isolation),
1366×768 unless noted, produced by `scripts/capture_screenshots.py` into `docs/figures/`.

Routes (React Router): `/` landing · `/analyst` · `/analyst/case/:id` · `/demo` ·
`/merchant` · `/merchant/case/:id` · `/cardmember` · `/cardmember/case/:id`.

---

## Section 19 — Page-by-page

### 19.1 Landing (`/`) — target: everyone
Dark navy hero with headline *"Resolve disputes in minutes, not weeks."*, CTAs
*Open Analyst Console* / *Explore Demo Cases*, four principle chips, the 10-layer pipeline
strip, three audience cards, and the honesty notice (synthetic data + DEMO MODE labelling).
Header (all pages): wordmark **FRICTIONLESS / Dispute Resolution Intelligence**, nav links,
and the subtle `DEMO MODE · SYNTHETIC DATA` indicator (opens the system drawer).

![Landing](figures/fig01_landing.png)
*Figure 5.1 — Landing page.*

### 19.2 Analyst Dashboard (`/analyst`) — target: analyst
Metrics strip (total disputes, auto-resolved %, escalated, awaiting merchant, amount at risk,
avg resolution, analyst hours saved, integrity flags). Chart row 1: filed-vs-auto trend,
resolution donut (5 outcomes), categories bar. Row 2: evidence completeness, integrity
suspicion histogram, confidence distribution. Bottom: curated demo cases table + feedback loop
panel. Buttons: **Export report (CSV)** (downloads `/api/reports/disputes.csv`) and
**Run Live Demo** (→ `/demo`). Clicking a case row opens the Case Workspace.

![Analyst dashboard](figures/fig13_analyst_dashboard.png)
*Figure 5.2 — Operations Command Center (1440×900).*

### 19.3 Demo Page (`/demo`) — target: presenter
Compact scenario chips (title, party, amount, outcome badge) rendered from
`/api/demo/cases` — data-driven, not hard-coded. Selecting a chip mounts the analyst
Case Workspace for that case.

![Demo page](figures/fig22_demo_page.png)
*Figure 5.3 — Demo scenario selector.*

### 19.4 Case Workspace (`/*/case/:id`) — all three roles
Header: case number + action badge + integrity badge + status tag; parties line
(member → merchant · product · amount); metadata row (filed, transaction, channel,
dispute type, reason code, merchant dispute rate); analyst-only **RUN AI RESOLUTION**.
Three columns: left = case overview, classification, burden of proof; center = evidence
investigation grid (click → viewer), merchant response panel (merchant role) with
**encrypted receipt upload**, audit trail; right = decision panel (score, action,
confidence, refund, diverging contribution bars), integrity notice, explanation,
analyst-only counterfactual + override form.

![Case workspace](figures/fig18_case_workspace_analyst.png)
*Figure 5.4 — Analyst case workspace, pre-decision.*

**Evidence viewer.** Clicking a tile opens the modal: image stage with zoom controls;
side panel with verification status, acquired date, strength, band, and — once scored —
the AI assessment block — an aggregate badge plus **per-stage** REAL/DEMO badges and model names
(Stage A · Product Verification, Stage B · Damage Assessment), Stage A match/similarity/threshold,
Stage B damaged/severity/confidence + description. A stage shows REAL only if that model loaded.

![Evidence viewer pre-analysis](figures/fig08_evidence_analysis.png)
*Figure 5.5 — Evidence viewer before the pipeline (strength unscored).*

![Evidence AI analysis](figures/fig08b_evidence_ai_analysis.png)
*Figure 5.6 — Evidence viewer after scoring: strength 0.87 STRONG, Stage A match 0.82 ≥ 0.70,
Stage B SEVERE @ 0.86. Per-stage badges show each model's actual mode. Captured on a CPU host
(both DEMO); on the RTX 3050 Ti both stages run REAL — Stage A CLIP ViT-L/14, Stage B
BLIP VQA Base (`Salesforce/blip-vqa-base`).*

**Live pipeline.** RUN AI RESOLUTION opens the overlay: numbered 10-stage timeline streaming
via SSE; each row shows detail + elapsed ms; verdict banner on completion.

![Pipeline running](figures/fig19_ai_resolution_running.png)
*Figure 5.7 — Pipeline overlay (stages streaming).*

![Verdict overlay](figures/fig20_decision_verdict_overlay.png)
*Figure 5.8 — Completed pipeline: RESOLVED IN FAVOUR OF CARD MEMBER · +0.41 · 81% · ₹75,000.*

![Decision panel](figures/fig20b_decision_result_panel.png)
*Figure 5.9 — Post-decision workspace with contribution bars and explanation.*

### 19.5 Merchant Portal (`/merchant`) — target: merchant
**Select merchant** dropdown (from `/api/identities/merchants`), "Showing disputes for: X ·
scoped server-side", metrics strip, disputes table (member name masked), **Export report (CSV)**.
Clicking a row opens the merchant Case Workspace (response window, evidence checklist,
encrypted upload, submit response → recalculation message).

![Merchant portal](figures/fig14_merchant_portal.png)
*Figure 5.10 — Merchant portal scoped to ElectroMart; member shown as "R•••• S•••••".*

![Merchant case upload](figures/fig07_merchant_case_evidence_upload.png)
*Figure 5.11 — Merchant case workspace with response form + encrypted upload.*

![Merchant scoping at scale](figures/fig15_merchant_scoped_scale.png)
*Figure 5.12 — Merchant with 198 synthetic disputes: server-side scoping at scale.*

### 19.6 Card Member Portal (`/cardmember`) — target: card member
**Select card member** dropdown, own-disputes metrics, table, export button. Case view is the
simplified trust-first layout: timeline, decision, refund, plain-language "why", evidence list —
no scores, model names or internal taxonomy.

![Card member portal](figures/fig16_cardmember_portal.png)
*Figure 5.13 — Card member portal with selector.*

![Card member case](figures/fig17_cardmember_scoped.png)
*Figure 5.14 — Card member case view (plain language).*

### 19.7 System drawer
The header indicator opens the drawer: requested/effective AI mode, classification backend,
**per-stage** vision backends (Stage A / Stage B each with model + real/demo), NLP backend,
torch/transformers flags, CUDA/GPU details, offline-first notice. Values come from
`GET /api/system` and reflect the *actually loaded* models. This is the only place hardware
details appear (Section 9 requirement).

![System drawer](figures/fig_sys_drawer.png)
*Figure 5.15 — System & model diagnostics drawer.*

### 19.8 States
* Loading: "Loading case…" / "Loading command center…" text.
* Empty: "No disputes for this merchant/card member." table row.
* Errors: notices with the API error message; missing identity → link back to portal.

---

## Section 21 — UI Design System

| Aspect | Implementation (`frontend/src/styles.css`) |
|---|---|
| Fonts | Inter Variable (body) + Manrope Variable (headings), bundled via @fontsource (offline) |
| Type scale | page 24px; section 13–15px; body 12.5–13px; labels 10–11px uppercase; tabular numerals |
| Palette | navy `#0B1628/#12233D`; blue `#1677FF`; success `#0B8F6A`; warning `#C88719`; danger `#C83A3A`; neutrals `#F5F7FA/#EEF2F6`; text `#172033/#667085/#98A2B3` |
| Surfaces | `.panel` 1px borders, 8px radius, no heavy shadows; dividers over card stacks |
| Status | small 4px-radius badges: approve=green, deny/represent=red, request=amber, escalate=blue |
| Evidence | compact 52px thumbnails; STRONG/MODERATE/WEAK tinted chips |
| Decision | diverging centre-line contribution bars (green +/red −) |
| Density | tight rows so a case fits above the fold at 1366×768 |
| Responsive | workspace collapses to single column <1180px; metrics wrap |
| A11y | semantic headings, focus rings on inputs, icon+text buttons, contrast-safe tones |

Design rationale: an enterprise dispute-operations console — restraint, alignment and
information density over decorative cards (see brief §17–21).
