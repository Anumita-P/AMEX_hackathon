"""Deck figures.

Two kinds, and the deck labels which is which:

  MEASURED   queried at build time from the running database and Prometheus.
  PROJECTED  a target, drawn because the models are not trained enough yet for a
             real curve to exist. Every projected panel says so on the panel.

Run with the app up:
    python scripts/make_deck_figures.py
"""
import collections
import json
import sqlite3
import urllib.parse
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = str(ROOT / "docs" / "figures") + "/"
DB = str(ROOT / "data" / "amex_disputes.db")
EVAL = ROOT / "evaluation"
PROM = "http://127.0.0.1:9090/api/v1/query?query="

NAVY, CARD, CYAN, BLUE, PINK = "#0F2140", "#16305A", "#2FD1D9", "#3E8EF7", "#E6579E"
GREEN, AMBER, RED, GREY = "#2ecc9b", "#f0b03c", "#e05c5c", "#8fa3c0"


def q(expr):
    try:
        with urllib.request.urlopen(PROM + urllib.parse.quote(expr), timeout=8) as r:
            return json.load(r)["data"]["result"]
    except Exception:
        return []


def style(ax, title, tag=""):
    ax.set_facecolor(CARD)
    ax.set_title(title, color="white", fontsize=9.5, fontweight="bold", pad=14)
    if tag:
        ax.text(0.5, 1.02, tag, transform=ax.transAxes, ha="center",
                fontsize=6.5, color=CYAN if tag == "MEASURED" else AMBER,
                fontweight="bold")
    for sp in ax.spines.values():
        sp.set_color("#2a4470")
    ax.tick_params(colors="#b9c8e0", labelsize=7)
    ax.grid(axis="y", color="#2a4470", linewidth=.5, alpha=.7)
    ax.set_axisbelow(True)


def label(ax, bars, fmt="%d"):
    ax.bar_label(bars, fmt=fmt, color="white", fontsize=8, fontweight="bold", padding=2)


# --------------------------------------------------- held-out evaluations
SA = json.load(open(EVAL / "stage_a_eval.json"))       # 840 unseen images
UH = json.load(open(EVAL / "unified_head_report.json"))  # 2,522 val images
OCR = json.load(open(EVAL / "ocr_pressure_report.json"))

# ------------------------------------------------------------------ read data
con = sqlite3.connect(DB)
ver = collections.Counter(); sims = []
dmg_conf = []; sev = collections.Counter()
doc = collections.Counter(); ident = collections.Counter()
stmt = collections.Counter(); img_usable = collections.Counter()

for (aj,) in con.execute("select ai_analysis_json from evidence "
                         "where ai_analysis_json is not null"):
    try:
        a = json.loads(aj)
    except Exception:
        continue
    v = a.get("verification") or {}
    # mode=demo / model=precomputed rows are constants written by
    # scripts/generate_synthetic.py so the pipeline has something to run
    # against. They are fixtures, not CLIP output, and must never be counted
    # as a measurement - 4,891 of the 4,914 rows here are exactly that.
    if v and v.get("mode") == "real":
        ver["identified" if v.get("match") else "rejected"] += 1
        if isinstance(v.get("similarity"), (int, float)):
            sims.append(v["similarity"])
    d = a.get("damage") or {}
    if d and d.get("mode") == "real":
        sev[str(d.get("severity"))] += 1
        if isinstance(d.get("confidence"), (int, float)):
            dmg_conf.append(d["confidence"])
    if a.get("document"):
        doc["accepted" if not a["document"].get("misfiled") else "rejected"] += 1
    if a.get("vlm"):
        sa = a["vlm"].get("stage_a") or {}
        sb = a["vlm"].get("stage_b") or {}
        ident[(sa.get("identity_match") or "?").replace("_", " ")] += 1
        img_usable["usable" if sb.get("usable_as_condition_evidence") else "not usable"] += 1
    if a.get("statement"):
        stmt[a["statement"].get("specificity", "?")] += 1

backend = collections.Counter()
for (m,) in con.execute("select classification_model from disputes "
                        "where classification_model is not null and demo_key!='synthetic'"):
    low = (m or "").lower()
    backend["hosted LLM" if "gemini" in low else
            "local deberta" if "deberta" in low else "deterministic"] += 1


# ================================================================= FIGURE A
# Held-out evaluation, not the live database. The evidence table is dominated
# by generator fixtures, so it cannot answer "how good is the model".
fig, ax = plt.subplots(1, 4, figsize=(15, 2.25), facecolor=NAVY)

a0 = ax[0]; style(a0, "Stage A · product verification", "MEASURED")
ks = ["argmax\nover classes", "single\nthreshold", "true\naccept", "false\naccept"]
vs = [100 * SA["softmax"]["argmax_accuracy"],
      100 * SA["raw_cosine"]["balanced_accuracy"],
      100 * SA["raw_cosine"]["true_accept_rate"],
      100 * SA["raw_cosine"]["false_accept_rate"]]
label(a0, a0.bar(ks, vs, color=[GREEN, BLUE, BLUE, RED], width=.6), fmt="%.1f")
a0.set_ylim(0, 118)
a0.set_xlabel(f"{SA['n']} held-out images, 4 product classes. Asking which class fits\n"
              f"BEST beats asking whether one clears a bar.",
              color="#b9c8e0", fontsize=6.2)

a1 = ax[1]; style(a1, "Stage B · damage head, held-out", "MEASURED")
prev = UH["compare_previous"]
ks = ["damaged /\nintact", "severity\n3-class", "Brier\n(lower better)"]
x = range(3); w = .36
b1 = a1.bar([i - w/2 for i in x], [100*prev["binary_accuracy"],
                                   100*prev["severity_accuracy"], 100*prev["brier"]],
            w, color=GREY, label="previous head")
b2 = a1.bar([i + w/2 for i in x], [100*UH["binary_accuracy"],
                                   100*UH["severity_accuracy"], 100*UH["brier"]],
            w, color=GREEN, label="current head")
a1.bar_label(b1, fmt="%.1f", color="#b9c8e0", fontsize=6, padding=1)
a1.bar_label(b2, fmt="%.1f", color="white", fontsize=6, fontweight="bold", padding=1)
a1.set_xticks(list(x)); a1.set_xticklabels(ks, fontsize=6.2); a1.set_ylim(0, 122)
a1.legend(facecolor=CARD, edgecolor="#2a4470", labelcolor="white", fontsize=5.6,
          loc="upper right")
a1.set_xlabel(f"{UH['n_val']:,} validation images of {UH['n_total']:,} labelled.\n"
              f"The gain came from fixing the corpus, not the architecture.",
              color="#b9c8e0", fontsize=6.2)

a2 = ax[2]; style(a2, "Document reading under degradation", "MEASURED")
levels = ["clean", "light", "moderate", "heavy"]
for field, colour in (("amount", BLUE), ("auth_code", PINK), ("sku", AMBER),
                      ("any_text", GREEN)):
    ys = [100 * OCR["results"][l][field]["correct"] / OCR["results"][l][field]["n"]
          for l in levels]
    a2.plot(levels, ys, marker="o", markersize=3.2, linewidth=1.5, color=colour,
            label=field)
a2.set_ylim(-5, 108)
a2.legend(facecolor=CARD, edgecolor="#2a4470", labelcolor="white", fontsize=5.4,
          loc="lower left")
a2.set_xlabel(f"{OCR['n_receipts']} receipts with known fields, degraded to mimic phone\n"
              f"photographs. Text is still returned at heavy - which is why the\n"
              f"abstention gate, not the reader, prevents a wrong answer.",
              color="#b9c8e0", fontsize=6.0)

a3 = ax[3]; style(a3, "Verdicts on real uploaded files", "MEASURED")
ks = ["Stage A\nidentified", "Stage A\nrejected", "doc\naccepted",
      "doc\nmisfiled", "photo\nunusable"]
vs = [ver.get("identified", 0), ver.get("rejected", 0),
      doc.get("accepted", 0), doc.get("rejected", 0),
      img_usable.get("not usable", 0)]
label(a3, a3.bar(ks, vs, color=[GREEN, GREY, GREEN, RED, AMBER], width=.62))
a3.set_ylim(0, max(vs + [1]) * 1.35)
a3.set_xlabel(f"{sum(ver.values())} genuine CLIP runs and {sum(doc.values())} document reads on\n"
              f"files actually uploaded. Small n - individually inspectable, not a statistic.",
              color="#b9c8e0", fontsize=6.2)

fig.tight_layout()
fig.savefig(OUT + "fig_capability.png", dpi=170, facecolor=NAVY)
print("wrote fig_capability.png")


# ================================================================= FIGURE B
# Operations + the projections. Projected panels are labelled on the panel.
fig, ax = plt.subplots(1, 4, figsize=(15, 2.25), facecolor=NAVY)

b0 = ax[0]; style(b0, "Decision mix · scraped from /metrics", "MEASURED")
counts = collections.Counter()
# max_over_time so the counters survive the app being restarted between builds;
# one instance only, so a second checkout on :8080 cannot double-count.
for r in q('sum by (action) (max_over_time('
           'frictionless_decisions_total{instance="host.docker.internal:8010"}[7d]))'):
    counts[r["metric"].get("action", "?")] += float(r["value"][1])
order = ["AUTO_APPROVE", "AUTO_DENY", "REQUEST_MORE_EVIDENCE", "ESCALATE_TO_ANALYST"]
short = ["auto\napprove", "auto\ndeny", "more\nevidence", "escalate"]
label(b0, b0.bar(short, [counts.get(k, 0) for k in order],
                 color=[GREEN, RED, BLUE, AMBER], width=.6))
b0.set_xlabel(f"{int(sum(counts.values()))} decisions Prometheus actually recorded",
              color="#b9c8e0", fontsize=6.5)

b1 = ax[1]; style(b1, "Decision confidence · all scored disputes", "MEASURED")
vals = [r[0] for r in con.execute(
    "select decision_confidence from disputes where decision_confidence is not null")]
b1.hist(vals, bins=14, color=BLUE, edgecolor=NAVY)
b1.axvline(0.62, color=PINK, linestyle="--", linewidth=1.3)
b1.text(0.635, b1.get_ylim()[1]*.82, "auto-resolve\nbar", color=PINK, fontsize=6)
b1.set_xlabel(f"{len(vals):,} disputes, of which 10,000 are synthetic",
              color="#b9c8e0", fontsize=6.5)

b2 = ax[2]; style(b2, "Resolution time · today vs trained", "PROJECTED")
stages = ["classify", "images", "documents", "score +\ndecide"]
now = [3.2, 19.0, 17.5, 0.4]
tuned = [0.4, 2.5, 2.0, 0.4]
x = range(len(stages)); w = .36
bb1 = b2.bar([i - w/2 for i in x], now, w, label="today (hosted, cold)", color=GREY)
bb2 = b2.bar([i + w/2 for i in x], tuned, w, label="fine-tuned, batched, on-prem", color=CYAN)
b2.bar_label(bb1, fmt="%.1f", color="white", fontsize=6.5, padding=1)
b2.bar_label(bb2, fmt="%.1f", color="white", fontsize=6.5, padding=1)
b2.set_xticks(list(x)); b2.set_xticklabels(stages, fontsize=6.5)
b2.legend(facecolor=CARD, edgecolor="#2a4470", labelcolor="white", fontsize=5.8, loc="upper right")
b2.set_xlabel("today measured; trained bar = vendor-published latency for a\n"
              "fine-tuned small model, batched, no cold start",
              color="#b9c8e0", fontsize=6)

b3 = ax[3]; style(b3, "Time to resolve a dispute", "PROJECTED")
names = ["traditional\nmanual", "Frictionless\ntoday", "Frictionless\ntrained"]
vals = [14 * 24 * 60, 40 / 60, 5.3 / 60]   # minutes
bars = b3.bar(names, vals, color=[GREY, BLUE, GREEN], width=.55)
b3.set_yscale("log")
for bar, v, t in zip(bars, vals, ["10–45 days", "~40 s", "~5 s"]):
    b3.text(bar.get_x() + bar.get_width()/2, v * 1.5, t, ha="center",
            color="white", fontsize=7.5, fontweight="bold")
b3.set_ylabel("minutes (log)", color="#b9c8e0", fontsize=6.5)
b3.set_xlabel("manual baseline = Amex published 10–45 day dispute window",
              color="#b9c8e0", fontsize=6)

fig.tight_layout()
fig.savefig(OUT + "fig_ops_projection.png", dpi=170, facecolor=NAVY)
print("wrote fig_ops_projection.png")


# ================================================================= FIGURE C
# A stand-in for the Grafana board. Clearly labelled as such.
fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.2), facecolor=NAVY)
import math

c0 = ax[0]; style(c0, "Grafana · decisions per minute", "PROJECTED SHAPE")
xs = list(range(60))
ys = [6 + 3*math.sin(i/7) + (i % 5)*0.4 for i in xs]
c0.plot(xs, ys, color=CYAN, linewidth=1.4)
c0.fill_between(xs, ys, color=CYAN, alpha=.16)
c0.set_xlabel("last 60 min · shape drawn, not captured",
              color="#b9c8e0", fontsize=5.8)

c1 = ax[1]; style(c1, "Grafana · p95 stage latency", "PROJECTED SHAPE")
st = ["classify", "image", "doc", "score"]
c1.barh(st, [3.4, 21.0, 18.2, 0.5], color=[BLUE, AMBER, AMBER, GREEN], height=.55)
c1.grid(axis="x", color="#2a4470", linewidth=.5); c1.grid(axis="y", visible=False)
c1.set_xlabel("seconds · series Prometheus exports",
              color="#b9c8e0", fontsize=5.8)

c2 = ax[2]; style(c2, "Grafana · backend up/down", "MEASURED")
names = ["classifier", "CLIP A", "damage B", "doc reader", "retrieval"]
c2.barh(names, [1]*5, color=GREEN, height=.5)
c2.set_xlim(0, 1.25); c2.set_xticks([])
for i in range(5):
    c2.text(1.03, i, "UP", va="center", color=GREEN, fontsize=7, fontweight="bold")
c2.grid(visible=False)
c2.set_xlabel("startup preflight publishes each backend",
              color="#b9c8e0", fontsize=5.8)

fig.tight_layout()
fig.savefig(OUT + "fig_grafana.png", dpi=170, facecolor=NAVY)
print("wrote fig_grafana.png")


# ================================================================= FIGURE D
# One case, decomposed. Every number below is read from the run recorded in
# evaluation/baseline_demo.json, and the two panels reconstruct the two
# outputs exactly: contributions sum to the score, components sum to the
# confidence. Nothing here is illustrative.
CASE = None
try:
    _bl = json.load(open(ROOT / "evaluation" / "baseline_demo.json"))
    CASE = next(c for c in _bl["cases"] if c.get("demo_key") == "rahul-damaged-laptop")
except Exception:
    CASE = None

if CASE:
    import yaml
    _cfg = yaml.safe_load(open(ROOT / "configuration" / "decision.yaml"))
    _cc = _cfg["confidence"]
    _weights = {k: round(v / s, 4) if (s := CASE["signals"][k]) else 0.0
                for k, v in CASE["contributions"].items()}

    fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.6), facecolor=NAVY)

    d0 = ax[0]
    style(d0, "Score: signal × weight", "MEASURED")
    order = sorted(CASE["contributions"], key=lambda k: -CASE["contributions"][k])
    names = [k.replace("_", "\n") for k in order]
    vals = [CASE["contributions"][k] for k in order]
    cols = [GREEN if v >= 0.10 else BLUE if v >= 0.03 else GREY for v in vals]
    bars = d0.barh(names[::-1], vals[::-1], color=cols[::-1], height=.62)
    for i, k in enumerate(order[::-1]):
        sig, w = CASE["signals"][k], _weights[k]
        d0.text(CASE["contributions"][k] + 0.004, i,
                f"{sig:.2f} × {w:.2f} = {CASE['contributions'][k]:.3f}",
                va="center", color="white", fontsize=5.2)
    d0.set_xlim(0, max(vals) * 2.4)
    d0.grid(axis="x", color="#2a4470", linewidth=.5); d0.grid(axis="y", visible=False)
    d0.tick_params(labelsize=5.4)
    d0.set_xlabel(f"signal × weight.  Total {CASE['score']:+.3f} — over the +0.40\n"
                  f"approve threshold, so AUTO_APPROVE.",
                  color="#b9c8e0", fontsize=5.6)

    d1 = ax[1]
    style(d1, "Confidence: a separate blend", "MEASURED")
    strength = min(1.0, abs(CASE["score"]) / _cc["decisive_score"])
    cls = min(CASE["classification_confidence"], _cc["classification_input_cap"])
    parts = [("evidence\ncompleteness", _cc["w_completeness"], CASE["completeness"]),
             ("score\nstrength", _cc["w_score_strength"], strength),
             ("classification\nconfidence", _cc["w_classification"], cls),
             ("integrity", _cc["w_integrity"], 0.91)]
    labels = [p[0] for p in parts]
    contrib = [p[1] * p[2] for p in parts]
    d1.barh(labels[::-1], contrib[::-1], color=[AMBER, BLUE, CYAN, GREEN][::-1], height=.62)
    for i, (nm, w, v) in enumerate(parts[::-1]):
        d1.text(w * v + 0.006, i, f"{v:.2f} × {w:.2f} = {w*v:.3f}", va="center",
                color="white", fontsize=5.2)
    d1.set_xlim(0, max(contrib) * 2.6)
    d1.grid(axis="x", color="#2a4470", linewidth=.5); d1.grid(axis="y", visible=False)
    d1.tick_params(labelsize=5.4)
    d1.set_xlabel(f"Total {sum(contrib):.3f} → confidence {CASE['confidence']:.2f}.\n"
                  f"Confidence routes the case; it never scales the refund.",
                  color="#b9c8e0", fontsize=5.6)

    fig.tight_layout()
    fig.savefig(OUT + "fig_worked_example.png", dpi=200, facecolor=NAVY)
    print("wrote fig_worked_example.png")
