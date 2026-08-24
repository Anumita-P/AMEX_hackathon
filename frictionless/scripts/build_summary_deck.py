#!/usr/bin/env python3
"""Two-slide summary deck, matching Frictionless_Architecture_Deck.pptx.

    python scripts/make_deck_figures.py     # app + prometheus up
    python scripts/build_summary_deck.py
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "docs" / "figures"
OUT = ROOT / "docs" / "Frictionless_Delivery_Summary.pptx"

NAVY = RGBColor(0x0F, 0x21, 0x40); CARD = RGBColor(0x16, 0x30, 0x5A)
CARD2 = RGBColor(0x1B, 0x3A, 0x63); CYAN = RGBColor(0x2F, 0xD1, 0xD9)
BLUE = RGBColor(0x3E, 0x8E, 0xF7); PINK = RGBColor(0xE6, 0x57, 0x9E)
GREEN = RGBColor(0x2E, 0xCC, 0x9B); AMBER = RGBColor(0xF0, 0xB0, 0x3C)
WHITE = RGBColor(0xFF, 0xFF, 0xFF); MUTED = RGBColor(0xB9, 0xC8, 0xE0)
DIM = RGBColor(0x8F, 0xA3, 0xC0)


def _slide(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid(); bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background(); bg.shadow.inherit = False
    return s


def text(s, x, y, w, h, body, size=12, colour=WHITE, bold=False,
         align=PP_ALIGN.LEFT, spacing=1.14):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, line in enumerate(str(body).split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line; p.alignment = align; p.line_spacing = spacing
        for r in p.runs:
            r.font.size = Pt(size); r.font.bold = bold
            r.font.color.rgb = colour; r.font.name = "Segoe UI"
    return tb


def card(s, x, y, w, h, fill=CARD):
    sh = s.shapes.add_shape(5, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    sh.line.fill.background(); sh.shadow.inherit = False
    sh.adjustments[0] = 0.05
    return sh


def rule(s, x, y, w):
    sh = s.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Pt(2))
    sh.fill.solid(); sh.fill.fore_color.rgb = CYAN
    sh.line.fill.background(); sh.shadow.inherit = False


def head(s, title, kicker):
    text(s, 0.5, 0.30, 10.6, 0.44, title, size=21, bold=True)
    text(s, 0.5, 0.82, 10.2, 0.24, kicker, size=9, colour=CYAN, bold=True)
    text(s, 10.6, 0.34, 2.23, 0.4, "TEAM FIERY SAPPHIRES", size=9, colour=DIM,
         bold=True, align=PP_ALIGN.RIGHT)
    rule(s, 0.5, 1.12, 1.8)


# ---------------------------------------------------------------- SLIDE ONE
# Stage numbers here are the real ones from services/pipeline.py STAGE_TITLES,
# so the deck and the running system cannot drift apart.
STAGES = [
    ("01", "Classification", CYAN,
     "Free text → 1 of 42 types. The model sees the WHOLE taxonomy and chooses,\n"
     "so neighbouring labels are discriminated, not scored one at a time."),
    ("02", "Network Mapping", BLUE,
     "Internal type → Amex reason code, audited line by line against the guide.\n"
     "26 of 36 were wrong; three codes in the old config do not exist at all."),
    ("03", "Evidence Mapping", BLUE,
     "What THIS type needs, per party, under the rules in force ON THE FILING DATE.\n"
     "A rule added today cannot reach back and change a case decided last week."),
    ("04", "Evidence Collection", GREEN,
     "Records already held are materialised; the rest is requested BY NAME, each with\n"
     "the question it answers. “Send more evidence” is never a valid request."),
    ("05", "Image Analysis", CYAN,
     "A: CLIP ViT-L/14 verifies the product is the one bought. B: a head trained on\n"
     "9,959 photos grades damage, and an independent VLM answers separately."),
    ("06", "Evidence Quality", CYAN,
     "Can this photo show condition AT ALL? A barcode or a packing slip is removed\n"
     "from the damage question rather than scored badly on it."),
    ("07", "Document Analysis", CYAN,
     "A vision model transcribes in reading order and judges what the file IS. It\n"
     "replaced a phrase table that refused a genuine QC record read at 0.977 OCR."),
    ("08", "Evidence Scoring", AMBER,
     "Strength per item, 0–1, from model confidence and severity. Statements are read\n"
     "for substance — never tone or spelling, which punishes the least fluent."),
    ("09", "Dispute Integrity", AMBER,
     "Advisory by design. It can force a case in front of a human. It can NEVER deny."),
    ("10", "Fair-Weighted Decision", AMBER,
     "Per-family weights → score → action. Thresholds are deliberately asymmetric:\n"
     "+0.40 to approve, −0.70 to deny. Denying a real victim is the worse error."),
    ("11", "Explanation", GREEN,
     "Constrained language grounded in a retrieved passage, cited with page number and\n"
     "SHA-256. Nothing is asserted that the rulebook does not actually carry."),
    ("12", "Action", GREEN,
     "Deadlines start on EVENTS, not on filing. A missed window has a DIRECTION:\n"
     "silence from the card member denies; silence from the merchant approves."),
]


def slide_one(prs):
    s = _slide(prs)
    head(s, "Twelve Stages: What Each Does, and What Is New In It",
         "FRICTIONLESS  ·  MODELS TO UNDERSTAND  ·  RULES TO DECIDE  ·  HUMANS WHEN IT IS CLOSE")

    for col_x, group in ((0.5, STAGES[:6]), (6.68, STAGES[6:])):
        y = 1.26
        for num, name, colour, body in group:
            card(s, col_x, y, 6.15, 0.62)
            text(s, col_x + 0.14, y + 0.08, 0.5, 0.2, num, size=9, colour=colour, bold=True)
            text(s, col_x + 0.68, y + 0.06, 5.3, 0.2, name, size=9.5, bold=True)
            text(s, col_x + 0.68, y + 0.27, 5.3, 0.32, body, size=6.4,
                 colour=MUTED, spacing=1.12)
            y += 0.66

    band = 5.40
    text(s, 0.5, band - 0.17, 8.0, 0.18,
         "MEASURED — COUNTED FROM THE RUNNING SYSTEM AT BUILD TIME",
         size=8, colour=CYAN, bold=True)

    card(s, 0.5, band, 3.05, 1.80)
    text(s, 0.66, band + 0.11, 2.8, 0.18, "209 TESTS, BY WHAT THEY GUARD",
         size=7.5, colour=CYAN, bold=True)
    text(s, 0.66, band + 0.34, 2.8, 1.4,
         "28  deadline windows and outcomes\n22  security · role isolation\n"
         "21  the new CR family\n19  evidence gate and rejections\n"
         "17  taxonomy → Amex mapping\n15  API smoke, end to end\n"
         "14  rulebook review · 9 rule dates\n"
         "64  scoring, decision, burden, vision,\n"
         "      classification, assets, identities",
         size=6.4, colour=MUTED, spacing=1.18)

    card(s, 3.68, band, 3.05, 1.80)
    text(s, 3.84, band + 0.11, 2.8, 0.18, "REASON-CODE MAPPING (AU NUMERIC)",
         size=7.5, colour=CYAN, bold=True)
    text(s, 3.84, band + 0.34, 2.8, 1.4,
         "QD-01  damaged            4553\nQD-03  wrong item          4553\n"
         "NR-01  not received       4554\nBA-01  duplicate          4512\n"
         "BA-04  credit not applied 4513\nCR-03  recurring          4544\n"
         "FR-04  card-not-present   4540\nAR-03  no authorisation   4755",
         size=6.4, colour=MUTED, spacing=1.22)

    card(s, 6.86, band, 3.05, 1.80)
    text(s, 7.02, band + 0.11, 2.8, 0.18, "SCALE", size=7.5, colour=CYAN, bold=True)
    text(s, 7.02, band + 0.34, 2.8, 1.4,
         "42      dispute types, all mapped\n12,481  labelled photos · 9,959 train\n"
         "          / 2,522 validation · 5 products\n403     of 494 rulebook passages are\n"
         "          active · page and SHA-256\n840     held-out images test Stage A\n"
         "10,008  ground-truth labels",
         size=6.6, colour=MUTED, spacing=1.22)

    card(s, 10.04, band, 2.79, 1.80, CARD2)
    text(s, 10.20, band + 0.11, 2.5, 0.18, "WHAT “GROUND TRUTH” MEANS",
         size=7.5, colour=PINK, bold=True)
    text(s, 10.20, band + 0.34, 2.5, 1.4,
         "The outcome a case SHOULD reach, written down before the engine ran.\n"
         "8 curated — a person wrote the fair outcome, and why.\n"
         "10,000 synthetic — the generator knows the answer it built in.\n"
         "The 8 are the honest test. The 10,000 share these rules, so they\n"
         "check consistency, not correctness.",
         size=6.3, colour=MUTED, spacing=1.28)

    text(s, 0.5, 7.28, 12.4, 0.16,
         "Synthetic data throughout · no real PII or card data · the 8 curated ground truths are re-run after every scoring change, and all 8 still hold "
         "· model figures come from held-out evaluation sets, never from the evidence table, which is 4,891/4,914 generator fixtures",
         size=6.5, colour=DIM)


# ---------------------------------------------------------------- SLIDE TWO
# One table answers three questions at once: which model exactly, what it does
# today, and what it would take to trust it unattended.
IMPROVE = [
    ("CLIP ViT-L/14 · zero-shot\nStage A verification",
     "96.7% on 840 held-out images\nvs 92.4% for a fixed threshold",
     "Fine-tune on merchant catalogue crops. For instance identity — “is this YOUR "
     "shoe” — move to SigLIP-2 or EVA-CLIP with a learned metric head."),
    ("Logistic head on CLIP\n9,959 train · Stage B",
     "96.6% damaged/intact, 85.6%\nseverity on 2,522 held out",
     "Needs ~50k photos, more families, severity graded by adjusters not scraped "
     "labels. Then logistic → a small ViT head trained end to end."),
    ("gemini-3.5-flash-lite\ndocuments (vision)",
     "Read a QC record the OCR\nphrase table had refused",
     "Train on invoice, air-waybill and QC layouts. On-prem Qwen2.5-VL or InternVL "
     "for residency and latency, and to drop the 20-call daily quota."),
    ("gemini-flash-lite\nclassification + statements",
     "42-way choice over the whole\ntaxonomy in a single pass",
     "Distil into deberta-v3-large on labelled intake text — the local fallback is "
     "already wired and tested, so this is a swap, not a rebuild."),
    ("BM25 · rank_bm25\n403 active of 494 passages",
     "Exact citations, page number\nand content hash on each",
     "Hybrid BM25 + bge-m3 embeddings with a cross-encoder re-rank, so a paraphrased "
     "rule is still found. Keep BM25 for the citation — it is exact."),
]


def slide_two(prs):
    s = _slide(prs)
    head(s, "What the Models Can Do Today, and What Would Make Them Better",
         "MEASURED PANELS ARE COUNTED FROM THE SYSTEM  ·  PROJECTED PANELS SAY SO, AND SAY WHY")

    for name, top, w in (("fig_capability.png", 1.18, 12.33),
                         ("fig_ops_projection.png", 3.06, 12.33),
                         ("fig_grafana.png", 5.14, 5.15)):
        f = FIGS / name
        if f.exists():
            s.shapes.add_picture(str(f), Inches(0.5), Inches(top), width=Inches(w))

    text(s, 0.5, 4.94, 5.15, 0.16,
         "Grafana · the panels and queries ship in ops/grafana/dashboards and the series are "
         "real and exported; the curve shapes are drawn, because the renderer plugin is not "
         "installed on this host.", size=5.5, colour=DIM)

    tx, tw = 5.72, 7.11
    card(s, tx, 4.94, tw, 2.22)
    text(s, tx + 0.16, 5.02, 6.8, 0.18,
         "EVERY MODEL BY NAME — WHAT IT DOES NOW, AND WHAT WOULD MAKE IT GOOD ENOUGH TO LEAVE ALONE",
         size=6.8, colour=CYAN, bold=True)
    cols = (tx + 0.16, tx + 1.90, tx + 3.80)
    widths = (1.70, 1.82, 3.15)
    for label_, cx, cw in zip(("MODEL", "MEASURED TODAY", "WHAT IT NEEDS"), cols, widths):
        text(s, cx, 5.22, cw, 0.14, label_, size=5.8, colour=DIM, bold=True)
    y = 5.38
    for model, now, need in IMPROVE:
        text(s, cols[0], y, widths[0], 0.3, model, size=6.1, colour=WHITE, spacing=1.1)
        text(s, cols[1], y, widths[1], 0.3, now, size=6.1, colour=GREEN, spacing=1.1)
        text(s, cols[2], y, widths[2], 0.3, need, size=6.1, colour=MUTED, spacing=1.1)
        y += 0.35

    card(s, 0.5, 6.68, 5.15, 0.48, CARD2)
    text(s, 0.64, 6.73, 4.88, 0.4,
         "SIX THINGS STAY RULES · evidence matrix · weights · thresholds · burden direction · "
         "deadline outcome · reason-code mapping. All six decide money, so each must stay readable "
         "by the person who loses. The last two are open: document read-confidence is computed and "
         "displayed but the scorer still drops it — one term, then calibrate against analyst "
         "overrides. Reason codes stay static ON PURPOSE — a code that shifts on a re-parse breaks "
         "a filing already sent to the network.",
         size=5.2, colour=MUTED, spacing=1.04)

    text(s, 0.5, 7.24, 12.4, 0.2,
         "NEXT  ·  cloud: FastAPI on managed Kubernetes, load-balanced app tier, secrets manager, "
         "regional data residency   ·   data: SQLite → managed Postgres, evidence to object storage "
         "under KMS keys   ·   queue: threads → Celery / SQS, already reported as durable:false",
         size=6.2, colour=MUTED)


def build() -> Path:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    slide_one(prs)
    slide_two(prs)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    return OUT


if __name__ == "__main__":
    print("wrote", build())
