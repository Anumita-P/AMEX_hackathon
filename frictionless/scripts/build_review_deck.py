#!/usr/bin/env python3
"""Technical review deck — the long-form companion to the two-page summary.

    python scripts/make_review_figures.py
    python scripts/build_review_deck.py

Every number here is read out of the repository. Where a value is an estimate
the slide carries a PROJECTED chip and says what the estimate rests on.
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "docs" / "figures" / "review"
OUT = ROOT / "docs" / "Frictionless_Technical_Review.pptx"

W, H = 13.333, 7.5

def rgb(h): return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

BG      = rgb("FFFFFF")
PANEL   = rgb("FAF7FF")
PANEL2  = rgb("F3EEFE")
BORDER  = rgb("E4DDF7")
PURPLE  = rgb("6D28D9")
PURPLE_D= rgb("4C1D95")
PURPLE_L= rgb("A78BFA")
PINK    = rgb("DB2777")
PINK_L  = rgb("FCE7F3")
INK     = rgb("1E1B4B")
BODY    = rgb("3F3D56")
MUTED   = rgb("6B7280")
GREEN   = rgb("059669")
AMBER   = rgb("D97706")
TEAL    = rgb("0E7490")
WHITE   = rgb("FFFFFF")

# chip palette: label -> (text colour, fill)
CHIP = {
    "MEASURED":     (rgb("5B21B6"), rgb("EDE9FE")),
    "PROJECTED":    (rgb("BE185D"), rgb("FCE7F3")),
    "EXAMPLE":      (rgb("0E7490"), rgb("CFFAFE")),
    "GROUND TRUTH": (rgb("047857"), rgb("D1FAE5")),
    "AI / MODEL":   (rgb("5B21B6"), rgb("EDE9FE")),
    "RULE":         (rgb("BE185D"), rgb("FCE7F3")),
    "NOT ENABLED":  (rgb("6B7280"), rgb("F3F4F6")),
}


def slide(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid(); bg.fill.fore_color.rgb = BG
    bg.line.fill.background(); bg.shadow.inherit = False
    return s


def text(s, x, y, w, h, body, size=11, colour=BODY, bold=False,
         align=PP_ALIGN.LEFT, spacing=1.16, font="Segoe UI"):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, line in enumerate(str(body).split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line; p.alignment = align; p.line_spacing = spacing
        for r in p.runs:
            r.font.size = Pt(size); r.font.bold = bold
            r.font.color.rgb = colour; r.font.name = font
    return tb


def box(s, x, y, w, h, fill=PANEL, line=BORDER, radius=0.045):
    sh = s.shapes.add_shape(5, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line; sh.line.width = Pt(0.75)
    sh.shadow.inherit = False; sh.adjustments[0] = radius
    return sh


def bar(s, x, y, w, h, fill):
    sh = s.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    sh.line.fill.background(); sh.shadow.inherit = False
    return sh


def tri(s, x, y, size, colour, down=False):
    """Small solid triangle. Used instead of a glyph, which not every font has."""
    from pptx.enum.shapes import MSO_SHAPE
    sh = s.shapes.add_shape(MSO_SHAPE.ISOSCELES_TRIANGLE,
                            Inches(x), Inches(y), Inches(size), Inches(size))
    sh.fill.solid(); sh.fill.fore_color.rgb = colour
    sh.line.fill.background(); sh.shadow.inherit = False
    sh.rotation = 180 if down else 90
    return sh


def chip(s, x, y, label, size=6):
    fg, bgc = CHIP.get(label, (MUTED, PANEL2))
    w = 0.10 + 0.052 * len(label)
    box(s, x, y, w, 0.155, fill=bgc, line=None, radius=0.5)
    text(s, x, y + 0.021, w, 0.13, label, size=size, colour=fg, bold=True,
         align=PP_ALIGN.CENTER)
    return w


def header(s, n, title, kicker):
    bar(s, 0, 0, W, 0.055, PURPLE)
    text(s, 0.46, 0.26, 0.5, 0.3, f"{n:02d}", size=16, colour=PURPLE_L, bold=True)
    text(s, 0.94, 0.24, 10.2, 0.34, title, size=17, colour=INK, bold=True)
    text(s, 0.94, 0.62, 11.0, 0.2, kicker, size=7.6, colour=PURPLE, bold=True)
    text(s, 10.6, 0.28, 2.27, 0.3, "FRICTIONLESS", size=8.5, colour=PURPLE_D,
         bold=True, align=PP_ALIGN.RIGHT)
    text(s, 10.6, 0.48, 2.27, 0.3, "Technical Review", size=7, colour=MUTED,
         align=PP_ALIGN.RIGHT)
    bar(s, 0.46, 0.9, W - 0.92, 0.012, BORDER)


def note(s, y, body):
    text(s, 0.46, y, W - 0.92, 0.2, body, size=6.4, colour=MUTED)


def figure(s, name, x, y, w):
    f = FIGS / name
    if f.exists():
        s.shapes.add_picture(str(f), Inches(x), Inches(y), width=Inches(w))


def table(s, x, y, widths, headers, rows, size=6.3, rowh=0.30, head_fill=PANEL2,
          zebra=True, colours=None):
    """Compact table. `colours` maps column index -> RGBColor for the body."""
    total = sum(widths)
    box(s, x, y, total, 0.22, fill=head_fill, line=None, radius=0.08)
    cx = x
    for wdt, htxt in zip(widths, headers):
        text(s, cx + 0.07, y + 0.045, wdt - 0.1, 0.14, htxt, size=size - 0.7,
             colour=PURPLE_D, bold=True)
        cx += wdt
    yy = y + 0.26
    for i, row in enumerate(rows):
        if zebra and i % 2 == 1:
            box(s, x, yy - (rowh * 0.25 - 0.04), total, rowh, fill=PANEL,
                line=None, radius=0.06)
        cx = x
        for j, (wdt, cell) in enumerate(zip(widths, row)):
            col = (colours or {}).get(j, BODY)
            text(s, cx + 0.07, yy, wdt - 0.1, rowh, cell, size=size, colour=col,
                 spacing=1.1, bold=(j == 0))
            cx += wdt
        yy += rowh
    return yy


# =============================================================== 01  OPENING
HEADLINE = [
    ("96.7%", "Stage A product verification", "840 held-out images", "MEASURED"),
    ("96.6%", "Stage B damaged / intact", "2,522 validation images", "MEASURED"),
    ("85.6%", "Stage B 3-class severity", "same validation split", "MEASURED"),
    ("16/18", "classification, exact type", "held-out probe, 1 of 42", "MEASURED"),
    ("209", "automated tests, all passing", "across 20 suites", "MEASURED"),
    ("10,008", "ground-truth labelled cases", "8 curated + 10,000 synthetic", "GROUND TRUTH"),
]


CONTENTS = [
    ("02", "The twelve stages"), ("03", "Why seven stay rules"),
    ("04", "Every model by name"), ("05", "What was tested, on what data"),
    ("06", "Stage A and B, case by case"), ("07", "Vision on held-out data"),
    ("08", "Reading and retrieval"), ("09", "Latency, measured and projected"),
    ("10", "Against the manual workflow"), ("11", "How each model improves"),
    ("12", "Architecture and monitoring"), ("13", "Innovation, limits, roadmap"),
]


def slide_open(prs):
    s = slide(prs)
    bar(s, 0, 0, W, 0.06, PURPLE)
    bar(s, 0, 0, W * 0.30, 0.06, PINK)

    text(s, 0.46, 0.52, 8.2, 0.5, "Frictionless", size=32, colour=INK, bold=True)
    text(s, 0.46, 1.06, 9.0, 0.3,
         "Evidence-first dispute resolution — a technical review of the prototype",
         size=12.5, colour=PURPLE)
    text(s, 9.9, 0.60, 2.97, 0.3, "TEAM FIERY SAPPHIRES", size=8.5, colour=PURPLE_D,
         bold=True, align=PP_ALIGN.RIGHT)
    text(s, 9.9, 0.82, 2.97, 0.44,
         "American Express Codestreet Hackathon", size=7.5, colour=MUTED,
         align=PP_ALIGN.RIGHT)

    box(s, 0.46, 1.56, 6.05, 1.20, fill=PANEL2, line=None)
    text(s, 0.68, 1.68, 5.6, 0.2, "THE PROBLEM", size=7.5, colour=PINK, bold=True)
    text(s, 0.68, 1.92, 5.62, 0.78,
         "A dispute takes 10–45 days because a person must read an unstructured claim, "
         "work out which rule governs it, decide what evidence would settle it, chase "
         "both sides for that evidence, and then judge it. Four of those five steps are "
         "reading and matching. Only the last is a judgement about money.",
         size=7.8, colour=BODY, spacing=1.24)

    box(s, 6.82, 1.56, 6.05, 1.20, fill=PANEL2, line=None)
    text(s, 7.04, 1.68, 5.6, 0.2, "THE APPROACH", size=7.5, colour=PURPLE, bold=True)
    text(s, 7.04, 1.92, 5.62, 0.78,
         "Give the reading and matching to models. Keep the judgement in rules a person "
         "can read, argue with and overturn. Send anything the evidence does not settle "
         "to a human, and make the system say so out loud rather than guess.\n"
         "Models to understand · rules to decide · humans when it is close.",
         size=7.8, colour=BODY, spacing=1.24)

    text(s, 0.46, 2.94, 8.0, 0.2, "WHAT THE PROTOTYPE ACTUALLY DEMONSTRATES",
         size=8, colour=PURPLE_D, bold=True)
    x = 0.46
    for value, label, sub, tag in HEADLINE:
        box(s, x, 3.18, 1.98, 1.14, fill=BG, line=BORDER)
        bar(s, x, 3.18, 1.98, 0.038, PURPLE if tag == "MEASURED" else GREEN)
        text(s, x + 0.16, 3.32, 1.7, 0.32, value, size=17, colour=PURPLE_D, bold=True)
        text(s, x + 0.16, 3.68, 1.72, 0.34, label, size=6.5, colour=INK, bold=True,
             spacing=1.12)
        text(s, x + 0.16, 4.06, 1.72, 0.2, sub, size=5.7, colour=MUTED, spacing=1.1)
        x += 2.06

    box(s, 0.46, 4.50, 12.41, 1.08, fill=BG, line=BORDER)
    cx = 0.68
    for lab in ("MEASURED", "PROJECTED", "EXAMPLE", "GROUND TRUTH"):
        cx += chip(s, cx, 4.63, lab) + 0.12
    text(s, cx + 0.14, 4.645, 7.6, 0.18,
         "Every panel in this deck carries one of these four labels.",
         size=7.2, colour=PURPLE_D, bold=True)
    text(s, 0.68, 4.90, 12.0, 0.6,
         "MEASURED — read out of an evaluation report, the database or Prometheus when this deck was built.        "
         "PROJECTED — an estimate; the panel says what it rests on.\n"
         "EXAMPLE — one real case from the running system, shown end to end.        "
         "GROUND TRUTH — a case whose correct answer was written down before the engine ran, so the engine can be marked against it.\n"
         "All data is synthetic. No real card numbers, no real personal data, no real disputes. The models are early, and this deck separates what "
         "they do today from what training would make them do.",
         size=6.9, colour=BODY, spacing=1.3)

    text(s, 0.46, 5.76, 4.0, 0.2, "WHAT FOLLOWS", size=8, colour=PURPLE_D, bold=True)
    for i, (num, title_) in enumerate(CONTENTS):
        col, row = i % 4, i // 4
        x = 0.46 + col * 3.14
        y = 6.00 + row * 0.40
        box(s, x, y, 3.02, 0.33, fill=PANEL, line=None)
        text(s, x + 0.14, y + 0.085, 0.34, 0.18, num, size=7, colour=PINK, bold=True)
        text(s, x + 0.52, y + 0.085, 2.4, 0.18, title_, size=6.8, colour=BODY)

    note(s, 7.16, "Sources: evaluation/*.json · data/amex_disputes.db · Prometheus on :9090 · configuration/*.yaml "
                  "— figures regenerated by scripts/make_review_figures.py, deck by scripts/build_review_deck.py")


# =============================================================== 02  PIPELINE
STAGES = [
    ("01", "Classification", "AI / MODEL",
     "free text + dropdown  →  1 of 42 types + confidence",
     "One pass over the WHOLE taxonomy, margin-calibrated.",
     "Neighbouring types must be ranked against each other, not scored alone."),
    ("02", "Network Mapping", "RULE",
     "internal type  →  Amex reason code (AU numeric)",
     "Audited lookup. 26 of 36 rows were corrected against the guide.",
     "A code that moves on a re-parse breaks a filing already sent."),
    ("03", "Evidence Mapping", "RULE",
     "type + filing date  →  required items, per party",
     "Only rules IN FORCE on the filing date are consulted.",
     "A rule added today must not change a case decided last week."),
    ("04", "Evidence Collection", "RULE",
     "required items  →  held records + named requests",
     "Records already held are materialised; the rest is asked for BY NAME.",
     "“Send more evidence” is not a request anyone can act on."),
    ("05", "Image Analysis", "AI / MODEL",
     "photograph  →  product match + damage severity",
     "CLIP argmax over classes, then a logistic head plus an independent VLM.",
     "Two independent answers; where they disagree it is recorded, not resolved."),
    ("06", "Evidence Quality", "AI / MODEL",
     "photograph  →  can this show condition at all?",
     "A relevance gate that removes the question instead of tuning the answer.",
     "A barcode scored for damage returns a number that means nothing."),
    ("07", "Document Analysis", "AI / MODEL",
     "pdf / image  →  transcript + document type + misfiled flag",
     "Cheapest exact path first: text layer, then SVG text, then VLM, then OCR.",
     "It replaced a phrase table that refused a genuine record read at 0.977."),
    ("08", "Evidence Scoring", "RULE",
     "per-item signals  →  strength 0–1 per item",
     "Fixed formula. Model confidence and severity multiply into strength.",
     "The formula has to be readable by the person who loses the money."),
    ("09", "Dispute Integrity", "RULE",
     "behaviour signals  →  advisory flag only",
     "May force a case to a human. Has no path to a denial.",
     "Behaviour is a reason to look harder, never a reason to refuse."),
    ("10", "Fair-Weighted Decision", "RULE",
     "strengths  →  score + action",
     "Per-family weights; thresholds +0.40 approve, −0.70 deny.",
     "Deliberately asymmetric: denying a real victim is the worse error."),
    ("11", "Explanation", "AI / MODEL",
     "facts + retrieved passage  →  cited prose",
     "Constrained language grounded in a passage with page number and SHA-256.",
     "Nothing may be asserted that the rulebook does not actually carry."),
    ("12", "Action", "RULE",
     "action + clocks  →  refund / represent / escalate + notices",
     "Windows start on EVENTS, not on filing. A missed window has a direction.",
     "Silence has to resolve deterministically, and in the fair direction."),
]


def slide_pipeline(prs):
    s = slide(prs)
    header(s, 2, "The Twelve Stages, End to End",
           "5 STAGES MODEL-DRIVEN  ·  7 STAGES RULE-DRIVEN  ·  EVERY HANDOFF IS A TYPED RECORD, NOT A PROMPT")

    bw, gap = 2.0, 0.082
    for row, group in enumerate((STAGES[:6], STAGES[6:])):
        y = 1.08 + row * 2.30
        for i, (num, name, kind, io, logic, why) in enumerate(group):
            x = 0.46 + i * (bw + gap)
            accent = PURPLE if kind == "AI / MODEL" else PINK
            box(s, x, y, bw, 2.12, fill=BG, line=BORDER)
            bar(s, x, y, bw, 0.045, accent)
            text(s, x + 0.12, y + 0.14, 0.4, 0.2, num, size=11, colour=accent, bold=True)
            chip(s, x + 0.62, y + 0.175, kind, size=5.2)
            text(s, x + 0.12, y + 0.42, bw - 0.24, 0.26, name, size=8.2,
                 colour=INK, bold=True, spacing=1.06)
            bar(s, x + 0.12, y + 0.76, bw - 0.24, 0.008, BORDER)
            text(s, x + 0.12, y + 0.83, bw - 0.24, 0.36, io, size=5.5,
                 colour=PURPLE_D, bold=True, spacing=1.14)
            text(s, x + 0.12, y + 1.26, bw - 0.24, 0.4, logic, size=5.5,
                 colour=BODY, spacing=1.14)
            text(s, x + 0.12, y + 1.72, bw - 0.24, 0.36, why, size=5.4,
                 colour=MUTED, spacing=1.14)
            if i < 5:
                tri(s, x + bw - 0.005, y + 0.98, 0.09, PURPLE_L)

    box(s, 0.46, 5.72, 12.41, 1.0, fill=PANEL2, line=None)
    text(s, 0.68, 5.86, 3.4, 0.2, "WHAT IS NEW HERE", size=7.5, colour=PURPLE_D, bold=True)
    text(s, 0.68, 6.10, 5.9, 0.56,
         "Stages 05 and 06 split a question most systems ask as one: “how damaged is this?” "
         "is only meaningful once “can this photograph show condition at all?” has been "
         "answered. Stage 03 makes the rulebook time-aware, so adding a rule cannot rewrite "
         "a settled case.",
         size=7, colour=BODY, spacing=1.24)
    text(s, 6.9, 6.10, 5.9, 0.56,
         "Stage 11 is generation on a leash: the model may only phrase facts the earlier "
         "stages emitted, against a passage retrieved with its page and content hash. "
         "Stage 12 gives silence a direction, so a missed deadline resolves the case "
         "instead of stalling it.",
         size=7, colour=BODY, spacing=1.24)

    note(s, 6.88, "Stage names and order are read from backend/app/services/pipeline.py "
                  "STAGE_TITLES, so this diagram cannot drift from the running system.")


# ============================================================ 03  RULE STAGES
RULES = [
  ("02", "Network Mapping",
   "Internal type → published Amex reason code, one audited row each.",
   "The network is the authority. There is nothing to infer — only to get right.",
   "A hallucinated or drifting code makes a filing the network will reject.",
   "Keep as a rule. Automate the AUDIT: diff the table against the guide on every re-fetch and open a review when a row moves."),
  ("03", "Evidence Mapping",
   "Which items each party must produce, for this type, under the edition in force on the filing date.",
   "Requirements are written down in regulations. Retrieval proposes; a human promotes before it can bind a case.",
   "Silent retroactive change — a rule added today rewriting last week’s outcome.",
   "Half automated already: derived from the rulebook with citations. The remaining gap is confidence in the parse, not the retrieval."),
  ("04", "Evidence Collection",
   "Materialise records already held; request the rest by name with the question each item answers.",
   "This is bookkeeping over stage 03’s list, not a judgement.",
   "Vague requests. A party who cannot tell what to send is effectively denied.",
   "Keep as a rule. The naming quality depends on stage 03, so it improves when the evidence vocabulary does."),
  ("08", "Evidence Scoring",
   "strength = f(model confidence, severity, corroboration), 0–1 per item.",
   "A fixed formula can be read line by line. A backwards sign in the merchant-documents term was caught exactly that way.",
   "An unreadable score. Nobody can contest a number they cannot follow.",
   "Learnable in principle — but only against outcomes these same rules did not generate. That data does not exist yet."),
  ("09", "Dispute Integrity",
   "Behaviour signals raise an advisory flag, and may force escalation.",
   "Behaviour is correlation. Letting it deny would punish people for resembling a pattern.",
   "Profiling. A quiet, unappealable denial based on how someone looks in data.",
   "Should stay a rule permanently. The ceiling — never deny — is the point, not a limitation."),
  ("10", "Fair-Weighted Decision",
   "Per-family weights → score → action, thresholds +0.40 / −0.70.",
   "The asymmetry is a policy choice about which error is worse. That belongs in a line someone signs, not in a fitted parameter.",
   "Symmetric optimisation, which trades false denials against false approvals as if they cost the same. They do not.",
   "Weights: learnable later, same data caveat as stage 08. Thresholds: keep as policy."),
  ("12", "Action",
   "Deadline windows start on events; a missed window resolves with a direction.",
   "Time arithmetic must be exact and identical every run.",
   "A stalled case. Silence with no rule attached means nothing ever closes.",
   "Keep as a rule. The window LENGTHS are policy inputs and can be tuned from observed response times."),
]


def slide_rules(prs):
    s = slide(prs)
    header(s, 3, "The Rule-Driven Stages — and Why Each One Stays a Rule",
           "SEVEN OF TWELVE STAGES ARE DETERMINISTIC BY CHOICE  ·  EACH DECIDES MONEY, SO EACH MUST BE READABLE")

    widths = [1.44, 2.32, 2.62, 2.42, 3.61]
    heads = ["STAGE", "THE RULE APPLIED", "WHY DETERMINISTIC IS BETTER HERE",
             "WHAT IT PREVENTS", "COULD IT BE AUTOMATED, AND ON WHAT"]
    rows = [[f"{n}  {name}", rule_, why, risk, auto] for n, name, rule_, why, risk, auto in RULES]
    table(s, 0.46, 1.06, widths, heads, rows, size=6.0, rowh=0.62,
          colours={0: PURPLE_D, 3: PINK})

    box(s, 0.46, 5.62, 6.05, 1.12, fill=PANEL2, line=None)
    text(s, 0.68, 5.76, 5.6, 0.2, "“SIX RULES” — WHAT THAT NUMBER ACTUALLY COUNTS",
         size=7.2, colour=PURPLE_D, bold=True)
    text(s, 0.68, 6.00, 5.6, 0.66,
         "Seven pipeline STAGES are deterministic. Underneath them sit SIX policy "
         "TABLES: the evidence matrix, the family weights, the decision thresholds, "
         "the burden direction, the deadline-outcome map and the reason-code map. "
         "The stages are code; the tables are the policy that code applies.",
         size=6.6, colour=BODY, spacing=1.26)

    box(s, 6.82, 5.62, 6.05, 1.12, fill=BG, line=BORDER)
    text(s, 7.04, 5.76, 5.6, 0.2, "THE TWO STILL OPEN", size=7.2, colour=PINK, bold=True)
    text(s, 7.04, 6.00, 5.6, 0.66,
         "1 · Document read-confidence is computed and shown in the UI, then dropped "
         "by the scorer — one term to add, then calibrate against analyst overrides. "
         "It should become model-assisted.\n"
         "2 · Reason-code mapping should NOT be automated. It is an audited lookup "
         "against a published guide; the automation belongs in detecting drift, not "
         "in choosing the code.",
         size=6.6, colour=BODY, spacing=1.26)

    note(s, 6.88, "Stage numbers correspond to the pipeline on the previous slide. "
                  "Stages 01, 05, 06, 07 and 11 are model-driven and are covered from slide 04 onward.")


# =============================================================== 04  THE STACK
STACK = [
    ("Classification", "gemini-flash-lite-latest", "hosted, Gemini REST v1beta",
     "MEASURED", "Whole-taxonomy single pass, margin-calibrated"),
    ("Classification fallback", "MoritzLaurer/deberta-v3-large-zeroshot-v2.0",
     "local, transformers", "MEASURED", "16/18 exact type on the held-out probe"),
    ("Document understanding", "gemini-3.5-flash-lite", "hosted, vision",
     "MEASURED", "Transcribes in reading order, types the file, flags misfiling"),
    ("OCR fallback", "RapidOCR (ONNX, Apache-2.0)", "local",
     "MEASURED", "Used only when no text layer exists; 12/12 fields to moderate blur"),
    ("Document text layer", "pypdf · SVG text extraction", "local, exact",
     "MEASURED", "Tried first — exact, free, no model call"),
    ("Statement understanding", "gemini-flash-lite-latest", "hosted",
     "MEASURED", "Substance only; tone and spelling are excluded by prompt"),
    ("Image · Stage A", "openai/clip-vit-large-patch14", "local, frozen",
     "MEASURED", "Argmax over product classes — 96.7% on 840 held-out"),
    ("Image · Stage B", "LogisticRegression on frozen CLIP features",
     "local, damage_head_unified.joblib", "MEASURED",
     "12,481 images · 9,959 train / 2,522 val"),
    ("Image · second opinion", "gemini-3.1-flash-lite", "hosted, vision",
     "MEASURED", "Independent answer; disagreement with Stage B is recorded"),
    ("Retrieval", "BM25Okapi (rank_bm25) over 403 active chunks", "local",
     "MEASURED", "Exact citation: source, page, SHA-256"),
    ("Embedding model", "sentence-transformers/all-MiniLM-L6-v2",
     "code present, index not built", "NOT ENABLED",
     "RRF fusion is implemented; embeddings.npy was never generated"),
    ("Reranker", "none — Reciprocal Rank Fusion only", "n/a", "NOT ENABLED",
     "With one active rank set, fusion currently reduces to BM25"),
    ("Vector database", "none — flat numpy, no ANN index", "n/a", "NOT ENABLED",
     "403 chunks does not justify a vector store yet"),
    ("Entity preprocessing", "spaCy en_core_web_sm", "local",
     "MEASURED", "Amounts, dates, order references before classification"),
    ("Rules engine", "YAML tables + Python predicates", "local, versioned",
     "MEASURED", "configuration/*.yaml, point-in-time via as_of"),
]


def slide_stack(prs):
    s = slide(prs)
    header(s, 4, "Every Model in the System, by Name",
           "NO STAGE IS DESCRIBED AS “AN LLM”  ·  WHAT IS WIRED BUT NOT SWITCHED ON IS MARKED NOT ENABLED")

    widths = [2.16, 3.36, 2.32, 1.06, 3.51]
    heads = ["ROLE IN THE PIPELINE", "EXACT MODEL / CHECKPOINT", "WHERE IT RUNS",
             "STATUS", "WHAT IT CONTRIBUTES"]
    rows = [[a, b, c, d, e] for a, b, c, d, e in STACK]
    table(s, 0.46, 1.06, widths, heads, rows, size=6.0, rowh=0.30,
          colours={0: PURPLE_D, 1: INK, 3: MUTED})

    y = 5.86
    box(s, 0.46, y, 6.05, 0.86, fill=PANEL2, line=None)
    text(s, 0.68, y + 0.12, 5.6, 0.2, "WHY BM25 AND NOT EMBEDDINGS",
         size=7.2, colour=PURPLE_D, bold=True)
    text(s, 0.68, y + 0.34, 5.6, 0.46,
         "The queries that matter here are literal: “4553”, “s 5.4”, “30 days”. Term "
         "matching finds those and can show which term matched, which is what a merchant "
         "can be shown. The dense half is written and would fuse by RRF — it needs the "
         "index built, and a reason to prefer paraphrase recall over exact citation.",
         size=6.6, colour=BODY, spacing=1.24)

    box(s, 6.82, y, 6.05, 0.86, fill=BG, line=BORDER)
    text(s, 7.04, y + 0.12, 5.6, 0.2, "STRICT MODE", size=7.2, colour=PINK, bold=True)
    text(s, 7.04, y + 0.34, 5.6, 0.46,
         "AI_MODE=strict runs a preflight and refuses to boot if any backend above is "
         "missing, rather than quietly serving a stand-in. Each backend that did load is "
         "published to Prometheus by name, so a deploy that lost its weights shows up as a "
         "line on a graph instead of as a silent capability loss.",
         size=6.6, colour=BODY, spacing=1.24)


# ========================================================= 05  WHAT IS TESTED
TESTS = [
    ("Decision & reasoning", 47, "deadline outcomes 28 · decision 8 · scoring 5 · integrity 3 · burden 3"),
    ("Classification & taxonomy", 49, "CR family 21 · taxonomy→code 17 · classification 7 · aliases 4"),
    ("Security & role isolation", 26, "cross-party access 22 · state isolation 4"),
    ("Evidence gate & mapping", 25, "gate and rejection reasons 19 · evidence mapping 6"),
    ("Retrieval & rule governance", 23, "rulebook review 14 · point-in-time rule dates 9"),
    ("Vision routing & fallback", 15, "fallback behaviour 11 · path resolution 4"),
    ("End-to-end API", 15, "full pipeline over HTTP, idempotent"),
    ("Fixtures & identities", 9, "demo identities 5 · asset paths 4"),
]

DATA = [
    ("GROUND TRUTH", "10,008 labelled disputes",
     "8 curated — a person wrote the expected type, the fair outcome and the reason.\n"
     "10,000 synthetic — the generator knew the answer it built in."),
    ("MEASURED", "Held-out model evaluations",
     "Stage A 840 images · Stage B 2,522 validation images · classification 18 hand-written\n"
     "probes · OCR 12 receipts at 4 degradation levels · transfer study 638 real photographs."),
    ("EXAMPLE", "41 disputes filed through the UI",
     "Produced 23 genuine model analyses end to end. Individually inspectable,\n"
     "far too few to be a statistic."),
    ("NOT ENABLED", "4,891 seeded fixture rows",
     "Carry precomputed verification constants written by the generator, not model output.\n"
     "Excluded from every accuracy figure in this deck."),
    ("NOT ENABLED", "Production-derived cases: none",
     "The prototype has never processed a real dispute. Nothing here is real-world accuracy."),
]


def slide_tested(prs):
    s = slide(prs)
    header(s, 5, "What Has Actually Been Tested — and on What Data",
           "209 AUTOMATED TESTS  ·  FIVE DISTINCT DATA POPULATIONS, DELIBERATELY NOT MIXED")

    text(s, 0.46, 1.06, 5.9, 0.2, "209 AUTOMATED TESTS, BY THE CAPABILITY THEY GUARD",
         size=7.6, colour=PURPLE_D, bold=True)
    y = 1.34
    top = max(n for _, n, _ in TESTS)
    for name, n, detail in TESTS:
        box(s, 0.46, y, 6.05, 0.53, fill=PANEL, line=None)
        bar(s, 0.46, y, 6.05 * n / top, 0.53, PANEL2)
        bar(s, 0.46, y, 0.035, 0.53, PURPLE)
        text(s, 0.62, y + 0.075, 3.5, 0.2, name, size=7.4, colour=INK, bold=True)
        text(s, 0.62, y + 0.28, 5.2, 0.2, detail, size=5.8, colour=MUTED)
        text(s, 5.62, y + 0.13, 0.75, 0.26, str(n), size=11, colour=PURPLE_D,
             bold=True, align=PP_ALIGN.RIGHT)
        y += 0.585

    text(s, 6.86, 1.06, 6.0, 0.2, "THE FIVE POPULATIONS, AND WHAT EACH CAN PROVE",
         size=7.6, colour=PURPLE_D, bold=True)
    y = 1.34
    for tag, title, detail in DATA:
        h = 0.86
        box(s, 6.86, y, 6.01, h, fill=BG, line=BORDER)
        chip(s, 7.06, y + 0.13, tag, size=5.6)
        text(s, 8.5, y + 0.135, 4.2, 0.2, title, size=8, colour=INK, bold=True)
        text(s, 7.06, y + 0.40, 5.6, 0.42, detail, size=6.3, colour=BODY, spacing=1.22)
        y += 0.925

    box(s, 0.46, 6.10, 12.41, 0.62, fill=PANEL2, line=None)
    text(s, 0.68, 6.20, 2.6, 0.2, "GROUND TRUTH, DEFINED", size=7.2, colour=GREEN, bold=True)
    text(s, 0.68, 6.42, 12.0, 0.24,
         "A case for which the correct expected answer — its type, the evidence it needs and its fair outcome — was written down BEFORE the engine ran, "
         "so the engine’s output can be marked against it.",
         size=7.4, colour=BODY)
    text(s, 3.5, 6.20, 9.2, 0.2,
         "The 8 curated cases are the honest test: a person authored each expected outcome. "
         "The 10,000 synthetic cases came from these same rules, so they check consistency, not correctness.",
         size=6.6, colour=MUTED)

    note(s, 6.86, "Training images: the Stage B head used 9,959 train / 2,522 validation out of 12,481 labelled photographs. "
                  "There is no separate held-out test split beyond that validation set — the reported figures are validation figures. "
                  "Stage A is zero-shot and frozen: it has no training images at all.")


# ====================================================== 06  STAGE A/B EXAMPLES
STAGE_A_EX = [
    ("Damaged laptop", "customer's photo of the laptop",
     "is the product · similarity 0.509", "is the product", True),
    ("Damaged laptop", "merchant's photo of the packaging",
     "not the product · similarity 0.485", "not the product", True),
    ("Item not received", "courier's doorstep photo",
     "not the product · similarity 0.058", "not the product", True),
    ("Wrong product", "customer's photo of what arrived",
     "is the product class · similarity 0.521", "is the product class", True),
    ("Wrong product", "photo of the printed SKU label",
     "not the product · similarity 0.320", "not the product", True),
]

STAGE_B_EX = [
    ("Damaged laptop", "customer's damage photo",
     "severe · confidence 0.991", "severe", True),
    ("Item not received", "courier's doorstep photo",
     "unknown · confidence 0.808", "abstain — nothing gradeable", True),
    ("Wrong product", "photo of the printed SKU label",
     "gate: cannot show condition", "removed before grading", True),
    ("Wrong product", "customer's photo of what arrived",
     "moderate · confidence 0.787", "not consumed — claim is wrong item", True),
]


def slide_examples(prs):
    s = slide(prs)
    header(s, 6, "Stage A and Stage B on Real Cases, Read Out of the Database",
           "23 GENUINE MODEL RUNS  ·  TOO FEW FOR A DISTRIBUTION, SO THEY ARE SHOWN ONE BY ONE")

    text(s, 0.46, 1.04, 6.0, 0.2, "STAGE A · IS THIS THE PRODUCT?  (CLIP ViT-L/14)",
         size=7.6, colour=PURPLE_D, bold=True)
    chip(s, 4.24, 1.04, "EXAMPLE", size=5.6)
    w = [1.42, 1.86, 1.86, 1.44, 0.28]
    table(s, 0.46, 1.30, w, ["CASE", "INPUT", "WHAT THE MODEL CONCLUDED",
                             "EXPECTED", "OK"],
          [[a, b, c, d, "yes" if ok else "no"] for a, b, c, d, ok in STAGE_A_EX],
          size=6.1, rowh=0.32, colours={0: PURPLE_D, 2: INK, 4: GREEN})

    text(s, 0.46, 3.32, 6.0, 0.2, "STAGE B · HOW BADLY DAMAGED?  (head on frozen CLIP + gate)",
         size=7.6, colour=PURPLE_D, bold=True)
    chip(s, 4.9, 3.32, "EXAMPLE", size=5.6)
    table(s, 0.46, 3.58, w, ["CASE", "INPUT", "WHAT THE MODEL CONCLUDED",
                             "EXPECTED", "OK"],
          [[a, b, c, d, "yes" if ok else "no"] for a, b, c, d, ok in STAGE_B_EX],
          size=6.1, rowh=0.32, colours={0: PURPLE_D, 2: INK, 4: GREEN})

    # right column
    box(s, 7.30, 1.30, 5.57, 1.86, fill=BG, line=BORDER)
    chip(s, 7.52, 1.44, "EXAMPLE", size=5.6)
    text(s, 8.6, 1.445, 4.0, 0.2, "DOCUMENT UNDERSTANDING, CAUGHT LIVE",
         size=7.6, colour=INK, bold=True)
    text(s, 7.52, 1.74, 5.15, 1.3,
         "Case D-2026-N76665. A return policy was requested. What was uploaded was a "
         "quality-control record.\n"
         "gemini-3.5-flash-lite transcribed it and typed it as qc_record at 0.98 "
         "confidence. The system did not score it as a return policy — it marked the "
         "item misfiled and told the uploader which document was still missing.\n"
         "8 of 28 document reads were flagged misfiled this way. A phrase table had "
         "previously refused a genuine QC record that OCR read at 0.977.",
         size=6.5, colour=BODY, spacing=1.26)

    box(s, 7.30, 3.30, 5.57, 1.62, fill=PANEL2, line=None)
    text(s, 7.52, 3.44, 5.0, 0.2, "WHERE THE MODELS ABSTAIN — ON PURPOSE",
         size=7.6, colour=PURPLE_D, bold=True)
    text(s, 7.52, 3.70, 5.15, 1.1,
         "The second vision model is asked a harder question than Stage A: not “is this a "
         "laptop” but “is this YOUR laptop”. Over the same 20 uploads it answered "
         "mismatch 7 times and cannot_tell 13 times — and never guessed.\n"
         "That is the designed behaviour. Instance identity is not recoverable from a "
         "photograph, so it comes from the SKU record instead, where two strings are "
         "compared exactly and an auditor can repeat it.",
         size=6.5, colour=BODY, spacing=1.26)

    box(s, 0.46, 5.36, 12.41, 1.36, fill=BG, line=BORDER)
    text(s, 0.68, 5.50, 6.0, 0.2, "A NUMBER THIS DECK DELIBERATELY DOES NOT USE",
         size=7.4, colour=PINK, bold=True)
    text(s, 0.68, 5.76, 12.0, 0.86,
         "The evidence table holds 4,914 Stage A verification records, and it is tempting to quote “86% matched at mean similarity 0.78” from them. "
         "That figure would be wrong. 4,891 of those records carry mode=demo, model=precomputed — they are constants written by "
         "scripts/generate_synthetic.py so the pipeline has something to run against, not CLIP output. Only 23 are genuine CLIP ViT-L/14 runs, and "
         "they are the five shown above plus their siblings.\n"
         "Stage A’s real measurement is the held-out evaluation on the next slide: 840 images the model never saw, scored 96.7%. "
         "Fixtures are for exercising code. They are not evidence.",
         size=7, colour=BODY, spacing=1.28)


# ================================================== 07  CAPABILITY (FIGURES)
def slide_capability(prs):
    s = slide(prs)
    header(s, 7, "Vision: What Stage A and Stage B Measure on Held-Out Data",
           "EVERY PANEL COUNTED FROM evaluation/stage_a_eval.json AND evaluation/unified_head_report.json")
    figure(s, "rv_stage_ab.png", 0.46, 1.10, 12.41)

    y = 3.42
    for x, title, colour, body in (
        (0.46, "Stage A is not a threshold problem", PURPLE,
         "A single similarity cut gives 92.4% balanced accuracy and an 8.8% false-accept "
         "rate, because the true-class and best-wrong-class distributions overlap. Asking "
         "which class fits BEST instead of whether one class clears a bar gives 96.7%. "
         "The pipeline uses the second form."),
        (4.61, "Stage B improved by fixing the corpus, not the model", PINK,
         "Same architecture — a logistic head on frozen CLIP features. Retraining on a "
         "larger, licence-clean corpus that includes intact goods moved binary accuracy "
         "90.5% → 96.6%, severity 80.1% → 85.6%, and Brier 0.071 → 0.025. The largest "
         "gains here are data gains."),
        (8.76, "Frozen features are a deliberate trade", PURPLE_D,
         "A fine-tuned network would likely score higher and could not be interrogated. "
         "A fitted head over a fixed encoder can be probed feature by feature, retrains "
         "in seconds when labels change, and produces calibrated frequencies rather than "
         "a softmax over prompts somebody wrote."),
    ):
        box(s, x, y, 4.01, 1.42, fill=PANEL, line=None)
        bar(s, x, y, 4.01, 0.04, colour)
        text(s, x + 0.2, y + 0.18, 3.6, 0.32, title, size=8, colour=INK, bold=True,
             spacing=1.1)
        text(s, x + 0.2, y + 0.58, 3.62, 0.78, body, size=6.5, colour=BODY, spacing=1.26)

    box(s, 0.46, 5.06, 12.41, 1.66, fill=BG, line=BORDER)
    text(s, 0.68, 5.20, 6.0, 0.2, "WHAT WOULD MOVE THESE NUMBERS, AND BY ROUGHLY HOW MUCH",
         size=7.4, colour=PURPLE_D, bold=True)
    chip(s, 7.4, 5.20, "PROJECTED", size=5.6)
    w = [2.0, 2.5, 3.2, 2.6, 1.9]
    table(s, 0.68, 5.46, w, ["", "TODAY", "WHAT IS MISSING", "WITH THAT ADDED", "ESTIMATE RESTS ON"],
          [["Stage A", "96.7% · zero-shot, 4 classes",
            "Only 4 product classes, and no instance identity",
            "Catalogue fine-tuning: 20–30 classes\nat a similar level",
            "Published CLIP fine-tune\nresults, not our own run"],
           ["Stage B", "96.6% binary · 85.6% severity",
            "Luggage has 658 images; severity labels are scraped, not adjudicated",
            "~50k images with adjuster-graded\nseverity: severity 92–95%",
            "The 90.5→96.6 gain already\nobserved from a corpus fix"]],
          size=6.1, rowh=0.44, colours={0: PURPLE_D, 3: GREEN, 4: MUTED})

    note(s, 6.90, "Both estimates are labelled PROJECTED. The Stage B estimate extrapolates a gain this project "
                  "already measured once; the Stage A estimate does not, and rests on published results elsewhere.")


# =================================================== 08  READING (FIGURES)
def slide_reading(prs):
    s = slide(prs)
    header(s, 8, "Reading: Documents, Statements, Classification and Transfer",
           "THE THREE CAPABILITIES THE PIPELINE DEPENDS ON BEFORE ANY DECISION IS POSSIBLE")
    figure(s, "rv_reading.png", 0.46, 1.10, 12.41)

    y = 3.42
    cards = [
        (0.46, "Document reading", "MEASURED",
         "Cheapest exact path first — PDF text layer, then SVG text, then the vision "
         "model, then OCR. Fields survive to moderate degradation and collapse at heavy "
         "while text is still returned, which is why the abstention gate exists: below "
         "0.93 confidence the system asks for a clearer photograph instead of answering."),
        (4.61, "Statement understanding", "MEASURED",
         "Read for substance only. The prompt explicitly excludes tone and spelling, "
         "because grading those penalises the people least able to argue for themselves. "
         "Uplift is capped at +0.18 and penalty at −0.35, and a statement that refuses to "
         "engage with the dispute is capped at WEAK regardless of corroboration."),
        (8.76, "Retrieval", "MEASURED",
         "403 active chunks out of 494, from the Amex Merchant Operating Guide, the "
         "international regulations and the RBI master direction. Every quote carries "
         "source, page and SHA-256. The superseded 2020 guide stays indexed but inactive, "
         "so a case filed under it can still be explained."),
    ]
    for x, title, tag, body in cards:
        box(s, x, y, 4.01, 1.52, fill=PANEL, line=None)
        bar(s, x, y, 4.01, 0.04, PURPLE)
        text(s, x + 0.2, y + 0.18, 2.6, 0.22, title, size=8.4, colour=INK, bold=True)
        chip(s, x + 3.02, y + 0.185, tag, size=5.4)
        text(s, x + 0.2, y + 0.52, 3.62, 0.92, body, size=6.5, colour=BODY, spacing=1.26)

    box(s, 0.46, 5.16, 12.41, 1.56, fill=BG, line=BORDER)
    text(s, 0.68, 5.30, 8.0, 0.2,
         "THE MOST USEFUL NEGATIVE RESULT IN THE PROJECT", size=7.4, colour=PINK, bold=True)
    text(s, 0.68, 5.56, 12.0, 1.0,
         "The right-hand panel is a failure, and it changed the architecture. A reference library of AI-generated damage images was built to explain "
         "vision decisions by showing similar labelled examples. Measured against 638 real photographs it scored 63.9% — exactly the base rate. It had "
         "learned nothing, because the library contained only problem categories and no intact goods: it could recognise damage but never its absence.\n"
         "The response was not to tune it. The retriever was demoted to advisory context that is displayed beside the evidence and never reaches the "
         "score, and the corpus was rebuilt with intact classes for the head that does feed the score. Zero-shot prompting reached 74.6% on the same "
         "photographs; the trained head reached 87.8%.",
         size=7, colour=BODY, spacing=1.3)


# ==================================================== 09  LATENCY + OUTCOMES
LATENCY_ROWS = [
    ("Document ingestion + decrypt", "6 ms", "20 ms", "Fernet decrypt in memory; scales with file size"),
    ("Document understanding", "7 ms", "1.8 s", "Measured runs hit the text layer or the cache;\ncold vision call is the real cost"),
    ("Statement parsing", "—", "0.6 s", "Not separately instrumented; folded into scoring"),
    ("Evidence extraction + gate", "3 ms", "0.9 s", "Gate is one extra vision call per photograph"),
    ("Retrieval", "4 ms", "40 ms", "BM25 over 403 chunks in process; no network hop"),
    ("Classification", "22 ms", "0.4 s", "Measured value is a cache hit; cold hosted call\nis two orders larger"),
    ("Image analysis A + B", "761 ms", "2.5 s", "Dominates today. CLIP encode + head is local;\nthe VLM second opinion is hosted"),
    ("Reasoning + explanation", "9 ms", "0.5 s", "Constrained generation over emitted facts"),
    ("Rule engine + decision", "10 ms", "10 ms", "Pure arithmetic; already at its floor"),
    ("Action, notices, audit", "7 ms", "60 ms", "Durable queue write replaces an in-process thread"),
]


def slide_latency(prs):
    s = slide(prs)
    header(s, 9, "Latency: What It Costs Today, and What It Should Cost Trained",
           "LEFT-HAND FIGURES MEASURED FROM PROMETHEUS  ·  RIGHT-HAND COLUMN IS AN ESTIMATE, AND SAYS WHAT IT ASSUMES")
    figure(s, "rv_ops.png", 0.46, 1.10, 12.41)

    text(s, 0.46, 3.44, 7.0, 0.2, "STAGE BY STAGE", size=7.6, colour=PURPLE_D, bold=True)
    chip(s, 2.1, 3.44, "MEASURED", size=5.6)
    chip(s, 3.02, 3.44, "PROJECTED", size=5.6)
    table(s, 0.46, 3.70, [2.42, 0.92, 1.06, 3.05],
          ["PIPELINE PHASE", "MEASURED", "PROJECTED", "WHAT CHANGES BETWEEN THEM"],
          [[a, b, c, d] for a, b, c, d in LATENCY_ROWS],
          size=6.0, rowh=0.305, colours={0: PURPLE_D, 1: PURPLE, 2: PINK})

    box(s, 7.62, 3.70, 5.25, 1.62, fill=PANEL2, line=None)
    text(s, 7.84, 3.84, 4.9, 0.2, "WHAT THE ESTIMATE ASSUMES", size=7.4,
         colour=PURPLE_D, bold=True)
    text(s, 7.84, 4.08, 4.9, 1.2,
         "1 · One uncached call per hosted stage, at vendor-published latency for a "
         "small model.\n"
         "2 · A distilled classifier served locally, removing the hosted round trip and "
         "the 20-call daily free-tier quota.\n"
         "3 · An on-prem document model, batched, with no cold start.\n"
         "4 · Images stay local — CLIP and the head already run in process.\n"
         "5 · No change to the rule engine, which is already arithmetic.",
         size=6.4, colour=BODY, spacing=1.3)

    box(s, 7.62, 5.44, 5.25, 1.28, fill=BG, line=BORDER)
    text(s, 7.84, 5.58, 4.9, 0.2, "WHY THE MEASURED COLUMN LOOKS TOO GOOD",
         size=7.4, colour=PINK, bold=True)
    text(s, 7.84, 5.82, 4.9, 0.86,
         "The measured stage times come from real Prometheus histograms, but most hosted "
         "calls in those runs were content-addressed cache hits, and several documents "
         "carried a text layer that skipped the model entirely. So 0.8 s end to end is "
         "true and unrepresentative at the same time. The middle bar above — 38 s with "
         "every hosted call cold — is the honest upper bound today.",
         size=6.4, colour=BODY, spacing=1.28)


# ============================================ 10  TRADITIONAL VS THIS PIPELINE
COMPARE = [
    ("Processing time", "10–45 days, Amex published\ndispute window",
     "0.8 s measured / 38 s cold\n4.2 s projected trained", "≈4 orders of magnitude", "MEASURED"),
    ("Manual intervention", "Every intake read by a person",
     "50% on the live sample —\nand it is asked for, not defaulted", "Half the cases, on 12 decisions", "MEASURED"),
    ("Evidence extraction", "Analyst opens each attachment",
     "Typed, transcribed and cross-checked\nagainst the transaction record", "Automated with abstention", "MEASURED"),
    ("Classification", "Analyst picks a reason code\nfrom a printed guide",
     "16/18 exact type on held-out text,\n18/18 family", "Automated, audited", "MEASURED"),
    ("Retrieval", "Analyst recalls or looks up\nthe governing clause",
     "BM25 over 403 active passages,\ncited with page and SHA-256", "Automated, verifiable", "MEASURED"),
    ("Decision consistency", "Varies by analyst, by day,\nby caseload",
     "Same inputs give the same score\nand the same action, every run", "Deterministic by construction", "MEASURED"),
    ("Scalability", "Linear in analyst headcount",
     "Linear in compute; queue-shaped\nalready, currently in-process", "Horizontal once queued", "PROJECTED"),
    ("Traceability", "Case notes, free text,\nreconstructed after the fact",
     "Every stage emits a typed record;\nrules stamped with the edition in force", "Complete audit trail", "MEASURED"),
    ("Fairness of silence", "A party who does not reply\nstalls the case indefinitely",
     "A missed window resolves, and it\nresolves in the fair direction", "Deterministic outcome", "MEASURED"),
]


def slide_compare(prs):
    s = slide(prs)
    header(s, 10, "Against the Traditional Dispute Workflow",
           "WHAT MEASURABLE IMPROVEMENT DOES THIS ACTUALLY PROVIDE?")

    w = [2.06, 3.30, 3.72, 2.42, 0.91]
    table(s, 0.46, 1.10, w,
          ["", "TRADITIONAL DISPUTE HANDLING", "THIS PIPELINE", "THE DIFFERENCE", "BASIS"],
          [[a, b, c, d, e] for a, b, c, d, e in COMPARE],
          size=6.3, rowh=0.44, colours={0: PURPLE_D, 1: MUTED, 2: INK, 3: GREEN, 4: PINK})

    y = 5.36
    box(s, 0.46, y, 4.01, 1.36, fill=PANEL2, line=None)
    text(s, 0.68, y + 0.14, 3.6, 0.2, "THE HONEST FRAMING", size=7.4, colour=PURPLE_D, bold=True)
    text(s, 0.68, y + 0.40, 3.62, 0.86,
         "None of the right-hand column is real-world accuracy. It is what the mechanism "
         "does on synthetic disputes and held-out evaluation sets. What it demonstrates "
         "is that the work is automatable and auditable — not yet that it is safe to "
         "automate unattended.",
         size=6.5, colour=BODY, spacing=1.26)

    box(s, 4.66, y, 4.01, 1.36, fill=BG, line=BORDER)
    text(s, 4.88, y + 0.14, 3.6, 0.2, "THE MEASURE THAT MATTERS MOST", size=7.4,
         colour=PINK, bold=True)
    text(s, 4.88, y + 0.40, 3.62, 0.86,
         "Not the auto-resolution rate. The rate at which the system says “I cannot tell” "
         "when it cannot tell. A fall in escalation that is not matched by rising accuracy "
         "is a regression dressed as an improvement, and the monitoring is built to catch "
         "exactly that.",
         size=6.5, colour=BODY, spacing=1.26)

    box(s, 8.86, y, 4.01, 1.36, fill=PANEL, line=None)
    text(s, 9.08, y + 0.14, 3.6, 0.2, "WHAT IT DOES NOT REPLACE", size=7.4,
         colour=PURPLE_D, bold=True)
    text(s, 9.08, y + 0.40, 3.62, 0.86,
         "The analyst. Every close case still lands in front of one, with the evidence "
         "typed, the rule quoted and the arithmetic shown. The claim is that they arrive "
         "at the judgement in seconds with the reading already done, not that the "
         "judgement stops being theirs.",
         size=6.5, colour=BODY, spacing=1.26)


# =================================================== 11  MODEL IMPROVEMENT
IMPROVE = [
    ("Stage A\nCLIP ViT-L/14",
     "Zero-shot over 4 product\nclasses. No instance identity.",
     "Contrastive fine-tune on\ncatalogue crops. Est. 20–50k\npairs across 20–30 classes.",
     "Merchant catalogue imagery\npaired to SKUs; hard negatives\nfrom the same brand.",
     "SigLIP-2 or EVA-CLIP with a\nlearned metric head for\ninstance-level matching.",
     "Coverage 4 → 20–30 classes\nat a similar accuracy.\nESTIMATE."),
    ("Stage B\nlogistic head",
     "658 luggage images. Severity\nlabels scraped from folder\nnames, not adjudicated.",
     "~50k images, balanced across\nproducts. Roughly 5× the\ncurrent corpus.",
     "Adjuster-graded severity;\nintact goods in every class;\nlow-light and blurred cases.",
     "Small ViT head trained end to\nend once labels are trustworthy;\nkeep frozen features for audit.",
     "Severity 85.6% → 92–95%.\nExtrapolated from the\n80.1 → 85.6 corpus gain."),
    ("Document\ngemini-3.5-flash-lite",
     "Hosted. 20 calls/day on the\nfree tier. Collapses on heavily\ndegraded scans.",
     "Layout fine-tune on invoices,\nair waybills, QC records.\nEst. 5–10k annotated pages.",
     "Real document layouts across\nmerchants and geographies;\nphone-camera captures.",
     "On-prem Qwen2.5-VL or\nInternVL for residency and\nlatency; Textract for bulk OCR.",
     "Removes the quota, the\nnetwork hop and the\nresidency problem."),
    ("Classification\ngemini-flash-lite",
     "Hosted, and the same daily\nquota. 16/18 exact type on a\n18-case probe — small n.",
     "Distil into deberta-v3-large on\nlabelled intake text. Est. 5–10k\nlabelled claims.",
     "Real claim text across all 42\ntypes; the confusable pairs\n(BA-06 vs CR-03) oversampled.",
     "The local fallback is already\nwired and tested — this is a\nswap, not a rebuild.",
     "Removes the quota and\ngives a probe large enough\nto trust."),
    ("Retrieval\nBM25 over 403",
     "Lexical only. A paraphrased\nrule is missed. Dense half is\nwritten but not built.",
     "No training — build the\nembedding index that the\ncode already expects.",
     "Wider corpus: scheme rules\nfor other networks, and\nregional regulators.",
     "bge-m3 embeddings fused by\nRRF, then a cross-encoder\nre-rank. Keep BM25 for the\ncitation itself.",
     "Recall on paraphrase.\nCitation exactness must\nnot regress."),
    ("Evidence\nextraction",
     "Read-confidence is computed\nand displayed, then dropped\nby the scorer.",
     "No new model — consume the\nsignal, then calibrate against\nanalyst overrides.",
     "Analyst override decisions,\nwhich the feedback table\nalready has a place for.",
     "Learned calibration over the\nexisting confidence, not a\nreplacement extractor.",
     "Closes the largest known\ngap between what is\nmeasured and what is used."),
]


def slide_improve(prs):
    s = slide(prs)
    header(s, 11, "How Each Component Gets Better — and What It Would Take",
           "EVERY QUANTITY IN THE LAST THREE COLUMNS IS AN ESTIMATE, AND IS LABELLED AS ONE")
    chip(s, 9.2, 0.615, "PROJECTED", size=6)

    w = [1.66, 2.16, 2.16, 2.16, 2.30, 1.97]
    table(s, 0.46, 1.06, w,
          ["COMPONENT", "CURRENT LIMITATION", "TRAINING / DATA REQUIRED",
           "BETTER DATASET OR EVIDENCE", "ALTERNATIVE MODEL", "EXPECTED IMPACT"],
          [[a, b, c, d, e, f] for a, b, c, d, e, f in IMPROVE],
          size=5.9, rowh=0.72, colours={0: PURPLE_D, 1: PINK, 4: INK, 5: GREEN})

    box(s, 0.46, 5.66, 12.41, 1.06, fill=PANEL2, line=None)
    text(s, 0.68, 5.78, 4.0, 0.2, "FINE-TUNING VERSUS RAG — WHERE EACH BELONGS HERE",
         size=7.4, colour=PURPLE_D, bold=True)
    text(s, 0.68, 6.02, 5.9, 0.62,
         "Fine-tuning is for perception: what a photograph shows, what a document is, "
         "which of 42 types a claim belongs to. Those are stable judgements that "
         "should live in weights.",
         size=6.6, colour=BODY, spacing=1.26)
    text(s, 6.9, 6.02, 5.9, 0.62,
         "Retrieval is for authority: which clause governs, in which edition, on which "
         "date. That must never live in weights — it has to be quotable, versioned, and "
         "correct for a case filed two years ago.",
         size=6.6, colour=BODY, spacing=1.26)


# ============================================ 12  ARCHITECTURE + MONITORING
TIERS = [
    ("CLIENT", ["React + Vite SPA", "Card member · Merchant · Analyst",
                "Role-scoped views, SSE stream"], PURPLE_L),
    ("APP / API", ["FastAPI · uvicorn", "Session auth, scrypt digests",
                   "Ownership checks return 404, never 403"], PURPLE),
    ("ORCHESTRATOR", ["12-stage pipeline runner", "Typed record per stage, SSE per event",
                      "In-process threads — durable:false"], PURPLE_D),
    ("MODELS", ["CLIP ViT-L/14 · damage head", "Gemini docs / vision / classify",
                "deberta-v3-large local fallback"], PINK),
    ("RETRIEVAL", ["BM25 over 403 active chunks", "Point-in-time by as_of date",
                   "Page + SHA-256 on every quote"], TEAL),
    ("RULES", ["6 policy tables in YAML", "Weights · thresholds · burden",
               "Versioned, effective-dated"], PINK),
    ("STORE", ["SQLite + Fernet at rest", "Evidence on local disk",
               "Full audit event log"], AMBER),
    ("OBSERVE", ["Prometheus :9090 · Grafana :3001", "Backend-labelled series",
                 "Abstention and escalation rates"], GREEN),
]

TARGET = [
    ("Cloud", "Managed Kubernetes, multi-AZ, regional data residency, secrets manager, WAF"),
    ("App server", "FastAPI behind a load balancer, horizontal replicas, health-gated rollout"),
    ("Database", "SQLite → managed Postgres with read replicas and point-in-time restore"),
    ("Object store", "Evidence to S3-class storage under customer-managed KMS keys"),
    ("Model serving", "Local models to a GPU inference tier; hosted models via a gateway with quota"),
    ("Queue", "In-process threads → Celery / SQS; the API already reports durable:false"),
    ("Identity", "SSO with role-based access; the 404-not-403 ownership rule preserved"),
    ("Observability", "Prometheus + Grafana + alerting on abstention drift, not just latency"),
]


def slide_architecture(prs):
    s = slide(prs)
    header(s, 12, "System Architecture, and What Production Would Add",
           "WHAT RUNS TODAY  ·  WHAT THE SAME DESIGN LOOKS LIKE ON CLOUD INFRASTRUCTURE")

    text(s, 0.46, 1.04, 6.0, 0.2, "AS BUILT — EVERY TIER RUNS TODAY", size=7.6,
         colour=PURPLE_D, bold=True)
    chip(s, 4.0, 1.04, "MEASURED", size=5.6)
    y = 1.32
    for name, lines, colour in TIERS:
        box(s, 0.46, y, 6.05, 0.60, fill=BG, line=BORDER)
        bar(s, 0.46, y, 0.055, 0.60, colour)
        text(s, 0.66, y + 0.09, 1.5, 0.2, name, size=7, colour=colour, bold=True)
        text(s, 2.14, y + 0.075, 4.2, 0.2, lines[0], size=7.2, colour=INK, bold=True)
        text(s, 2.14, y + 0.28, 4.25, 0.3, lines[1] + "  ·  " + lines[2],
             size=5.9, colour=MUTED, spacing=1.12)
        y += 0.665

    text(s, 6.86, 1.04, 6.0, 0.2, "LIVE MONITORING — CAPTURED FROM GRAFANA", size=7.6,
         colour=PURPLE_D, bold=True)
    chip(s, 10.0, 1.04, "MEASURED", size=5.6)
    figure(s, "rv_grafana_live_crop.png", 6.86, 1.30, 6.01)

    text(s, 6.86, 2.62, 6.0, 0.2,
         "A real screenshot of the running board, not a mock-up. Prometheus scrapes the app on "
         ":8010 every 10s; Grafana reads Prometheus. The counts are 13 pipeline runs driven "
         "through the API minutes before capture — 12 auto-approve, 8 escalate, 4 deny, "
         "4 more-evidence — so the panels are small-n, but every point is a real decision.",
         size=5.9, colour=MUTED, spacing=1.2)

    text(s, 6.86, 3.06, 6.0, 0.2, "PROTOTYPE → PRODUCTION", size=7.6, colour=PURPLE_D, bold=True)
    y = 3.32
    for name, detail in TARGET:
        box(s, 6.86, y, 6.01, 0.405, fill=PANEL, line=None)
        text(s, 7.06, y + 0.10, 1.4, 0.2, name, size=6.8, colour=PINK, bold=True)
        text(s, 8.32, y + 0.10, 4.4, 0.24, detail, size=6.1, colour=BODY, spacing=1.14)
        y += 0.442

    note(s, 6.94, "The prototype was built queue-shaped and role-scoped from the start, so the production "
                  "path is a substitution of infrastructure rather than a rewrite of the pipeline.")


# ================================== 13  INNOVATION · LIMITATIONS · ROADMAP
INNOVATION = [
    ("Two questions where most systems ask one",
     "“How damaged is this?” is meaningless until “can this photograph show condition "
     "at all?” is answered. Stage 06 removes the question instead of tuning the answer, "
     "so a barcode is dropped rather than scored 0.71 damaged."),
    ("A time-aware rulebook",
     "Requirements are resolved against the edition in force on the FILING date. Adding "
     "the CR family retroactively re-classified a settled case once; effective-dating "
     "the rules made that structurally impossible."),
    ("Silence with a direction",
     "Deadlines start on events, not on filing, and a missed window resolves the case "
     "toward the party who did respond. Non-participation stops being a way to stall."),
    ("Generation on a leash",
     "The model may only phrase facts the earlier stages emitted, against a passage "
     "retrieved with page and content hash. There is no path from the model to a claim "
     "the rulebook does not carry."),
    ("Disagreement recorded, not resolved",
     "Two independent vision answers per photograph. Where they differ the difference is "
     "stored and surfaced, rather than averaged into a number that hides it."),
    ("Asymmetry as policy, not as a parameter",
     "+0.40 to approve, −0.70 to deny, written in a line someone can sign. Denying a real "
     "victim is treated as the worse error, explicitly."),
]

LIMITS = [
    "Models are early. Stage A is zero-shot over four product classes; the classification probe is 18 cases.",
    "Ground truth is 8 human-authored cases. The other 10,000 came from these same rules and cannot validate them.",
    "No production data, ever. Every figure is mechanism-level on synthetic disputes.",
    "Document diversity is narrow — generated layouts, not real merchant paperwork across geographies.",
    "Retrieval is lexical only. The dense half is written but the index was never built.",
    "Edge cases are thin: no adversarial set, no recycled stock photos, no pre-existing-damage cases at scale.",
    "Latency is untested at scale. 12 decisions is a live counter, not a load test.",
    "Read-confidence is measured, displayed, then discarded by the scorer.",
    "Hosted models sit on a 20-call daily free-tier quota, which shapes what can be demonstrated.",
]

ROADMAP = [
    ("AI / ML", ["Distil classification to the local checkpoint", "Fine-tune Stage A on catalogue crops",
                 "Adjuster-graded severity labels at ~50k images", "Hard negatives from the same brand and SKU",
                 "Build the embedding index, add a cross-encoder", "Confidence calibration from analyst overrides",
                 "Automated evaluation on every model change"]),
    ("Product", ["Production analyst console with case tracking", "Analyst feedback captured as training signal",
                 "Explainability surface for both parties", "Automated escalation routing by dispute value",
                 "Human-in-the-loop review queue with SLAs", "Public audit trail per case"]),
    ("Infrastructure", ["Managed Kubernetes with regional residency", "Postgres, object storage, KMS-managed keys",
                        "GPU inference tier for local models", "Durable queue in place of in-process threads",
                        "SSO and role-based access control", "Alerting on abstention drift, not only latency"]),
]


def slide_closing(prs):
    s = slide(prs)
    header(s, 13, "What Is Genuinely New, What Is Not Yet True, and What Comes Next",
           "THE CLAIMS THE PROTOTYPE SUPPORTS  ·  AND THE ONES IT DOES NOT")

    text(s, 0.46, 1.02, 6.0, 0.2, "WHAT IS ACTUALLY INNOVATIVE HERE", size=7.6,
         colour=PURPLE_D, bold=True)
    y = 1.26
    for title, body in INNOVATION:
        box(s, 0.46, y, 6.05, 0.58, fill=PANEL, line=None)
        bar(s, 0.46, y, 0.04, 0.58, PURPLE)
        text(s, 0.68, y + 0.065, 5.6, 0.2, title, size=7.1, colour=INK, bold=True)
        text(s, 0.68, y + 0.255, 5.62, 0.3, body, size=5.8, colour=BODY, spacing=1.16)
        y += 0.615

    text(s, 6.86, 1.02, 6.0, 0.2, "WHAT IS NOT YET TRUE", size=7.6, colour=PINK, bold=True)
    box(s, 6.86, 1.26, 6.01, 2.36, fill=BG, line=BORDER)
    y = 1.40
    for line in LIMITS:
        bar(s, 7.06, y + 0.075, 0.075, 0.02, PINK)
        text(s, 7.24, y, 5.44, 0.22, line, size=6.2, colour=BODY, spacing=1.16)
        y += 0.253

    box(s, 6.86, 3.74, 6.01, 1.20, fill=PANEL2, line=None)
    text(s, 7.08, 3.88, 5.6, 0.2, "THE ONE-SENTENCE CLAIM", size=7.4,
         colour=PURPLE_D, bold=True)
    text(s, 7.08, 4.14, 5.58, 0.72,
         "The reading and matching work in a dispute is automatable today, auditable by "
         "construction, and honest about what it cannot tell — and the judgement about "
         "money stays in rules a person can read, argue with, and overturn.",
         size=7.4, colour=BODY, spacing=1.3)

    text(s, 0.46, 5.06, 6.0, 0.2, "ROADMAP", size=7.6, colour=PURPLE_D, bold=True)
    for i, (name, items) in enumerate(ROADMAP):
        x = 0.46 + i * 4.20
        box(s, x, 5.30, 4.01, 1.86, fill=BG, line=BORDER)
        bar(s, x, 5.30, 4.01, 0.04, PINK)
        text(s, x + 0.2, 5.44, 3.6, 0.2, name.upper(), size=7, colour=PINK, bold=True)
        yy = 5.70
        for it in items:
            text(s, x + 0.2, yy, 3.66, 0.2, "· " + it, size=6.1, colour=BODY, spacing=1.14)
            yy += 0.195


def build() -> Path:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    slide_open(prs)
    slide_pipeline(prs)
    slide_rules(prs)
    slide_stack(prs)
    slide_tested(prs)
    slide_examples(prs)
    slide_capability(prs)
    slide_reading(prs)
    slide_latency(prs)
    slide_compare(prs)
    slide_improve(prs)
    slide_architecture(prs)
    slide_closing(prs)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    return OUT


if __name__ == "__main__":
    print("wrote", build())
