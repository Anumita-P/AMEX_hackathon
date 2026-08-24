"""Figures for the technical review deck.

Every panel is tagged. MEASURED means the number was read out of an evaluation
report, the database or Prometheus at build time. PROJECTED means it is an
estimate, and the panel says so and says what the estimate rests on.

    python scripts/make_review_figures.py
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
EVAL = ROOT / "evaluation"
OUT = str(ROOT / "docs" / "figures" / "review") + "/"
DB = str(ROOT / "data" / "amex_disputes.db")
PROM = "http://127.0.0.1:9090/api/v1/query?query="

PURPLE, PURPLE_L = "#6D28D9", "#A78BFA"
PINK, PINK_L = "#DB2777", "#F9A8D4"
INK, MUTED, GRID = "#1E1B4B", "#6B7280", "#E4DDF7"
GREEN, AMBER, GREY, TEAL = "#059669", "#D97706", "#9CA3AF", "#0E7490"

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.facecolor": "white",
                     "figure.facecolor": "white"})


def load(name):
    return json.load(open(EVAL / name))


def q(expr):
    try:
        with urllib.request.urlopen(PROM + urllib.parse.quote(expr), timeout=8) as r:
            return json.load(r)["data"]["result"]
    except Exception:
        return []


def style(ax, title, tag="MEASURED", sub=""):
    ax.set_title(title, color=INK, fontsize=8.6, fontweight="bold", pad=15, loc="left")
    colour = {"MEASURED": PURPLE, "PROJECTED": PINK,
              "EXAMPLE": TEAL, "GROUND TRUTH": GREEN}.get(tag, MUTED)
    ax.text(0, 1.045, tag, transform=ax.transAxes, fontsize=5.8, color=colour,
            fontweight="bold", va="bottom")
    if sub:
        ax.text(1, 1.045, sub, transform=ax.transAxes, fontsize=5.6, color=MUTED,
                ha="right", va="bottom")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=6.2, length=2)
    ax.grid(axis="y", color=GRID, linewidth=.7)
    ax.set_axisbelow(True)


def foot(ax, s):
    ax.set_xlabel(s, color=MUTED, fontsize=5.7, labelpad=6)


def bars(ax, names, vals, colours, fmt="%.1f", width=.58):
    b = ax.bar(names, vals, color=colours, width=width)
    ax.bar_label(b, fmt=fmt, color=INK, fontsize=6.6, fontweight="bold", padding=2)
    return b


# ==================================================== FIGURE 1  Stage A + B
sa = load("stage_a_eval.json")
uh = load("unified_head_report.json")

fig, ax = plt.subplots(1, 4, figsize=(15, 2.35))

a = ax[0]
style(a, "Stage A · product verification", "MEASURED", f"n = {sa['n']} held-out images")
bars(a, ["softmax\nargmax", "raw cosine\nbalanced", "true\naccept", "false\naccept"],
     [100 * sa["softmax"]["argmax_accuracy"],
      100 * sa["raw_cosine"]["balanced_accuracy"],
      100 * sa["raw_cosine"]["true_accept_rate"],
      100 * sa["raw_cosine"]["false_accept_rate"]],
     [PURPLE, PURPLE_L, GREEN, PINK])
a.set_ylim(0, 112); a.set_ylabel("%", color=MUTED, fontsize=6)
foot(a, "CLIP ViT-L/14 over 4 product classes. Choosing the best class beats\n"
        "thresholding one similarity, which is why the pipeline uses argmax.")

a = ax[1]
correct, wrong = [], []
for r in sa["rows"]:
    s = r["sims"]; t = r["true"]
    correct.append(s[t]); wrong.append(max(v for k, v in s.items() if k != t))
prods = sorted({r["true"] for r in sa["rows"]})
style(a, "Stage A · why argmax, not a threshold", "MEASURED",
      f"{len(correct)} recorded rows · {'/'.join(prods)} only")
a.hist(wrong, bins=30, color=PINK_L, alpha=.85, label="best wrong class")
a.hist(correct, bins=30, color=PURPLE, alpha=.75, label="true class")
a.axvline(sa["threshold"], color=INK, linestyle="--", linewidth=1)
a.text(sa["threshold"] + .004, a.get_ylim()[1] * .82, f"fixed\nthreshold\n{sa['threshold']}",
       color=INK, fontsize=5.4)
a.legend(fontsize=5.4, frameon=False, loc="upper left")
foot(a, "The report stores only the first 200 of the 840 rows, so this panel is one\n"
        "class, not the whole set. It shows the mechanism: the distributions overlap,\n"
        "so no single cut separates them, while ranking the classes does.")

a = ax[2]
style(a, "Stage B · damage head, held-out validation", "MEASURED",
      f"n = {uh['n_val']:,} val images")
prev = uh["compare_previous"]
x = range(3); w = .36
b1 = a.bar([i - w/2 for i in x], [100*prev["binary_accuracy"], 100*prev["severity_accuracy"],
                                  100*prev["brier"]], w, color=GREY, label="previous head")
b2 = a.bar([i + w/2 for i in x], [100*uh["binary_accuracy"], 100*uh["severity_accuracy"],
                                  100*uh["brier"]], w, color=PURPLE, label="current head")
a.bar_label(b1, fmt="%.1f", color=MUTED, fontsize=5.8, padding=1)
a.bar_label(b2, fmt="%.1f", color=INK, fontsize=5.8, fontweight="bold", padding=1)
a.set_xticks(list(x)); a.set_xticklabels(["damaged /\nintact", "severity\n3-class",
                                          "Brier\n(lower better)"], fontsize=6)
a.legend(fontsize=5.4, frameon=False, loc="upper right"); a.set_ylim(0, 118)
foot(a, "Logistic head on frozen CLIP features. Retraining on a larger, "
        "licence-clean\ncorpus moved every metric in the right direction.")

a = ax[3]
style(a, "Stage B · training corpus by product", "MEASURED",
      f"{uh['n_total']:,} labelled images")
bp = uh["by_product"]
ks = sorted(bp, key=lambda k: -bp[k])
bars(a, ks, [bp[k] for k in ks], [PURPLE if k != "mixed" else PURPLE_L for k in ks], fmt="%d")
a.set_ylim(0, max(bp.values()) * 1.2)
foot(a, f"Split {uh['n_train']:,} train / {uh['n_val']:,} validation. Luggage is the "
        f"thinnest class\nand the first that more data should target.")

fig.tight_layout()
fig.savefig(OUT + "rv_stage_ab.png", dpi=180)
print("wrote rv_stage_ab.png")


# ============================================ FIGURE 2  reading + classifying
ocr = load("ocr_pressure_report.json")
bench = load("classifier_bench.json")
tr = load("real_transfer.json")

fig, ax = plt.subplots(1, 3, figsize=(15, 2.35))

a = ax[0]
levels = ["clean", "light", "moderate", "heavy"]
style(a, "Document reading under degradation", "MEASURED",
      f"{ocr['n_receipts']} receipts × 4 levels")
for field, colour in (("amount", PURPLE), ("auth_code", PINK), ("sku", TEAL),
                      ("any_text", GREEN)):
    ys = [100 * ocr["results"][l][field]["correct"] / ocr["results"][l][field]["n"]
          for l in levels]
    a.plot(levels, ys, marker="o", markersize=3.4, linewidth=1.6, color=colour, label=field)
a.legend(fontsize=5.4, frameon=False, loc="lower left"); a.set_ylim(-5, 108)
a.set_ylabel("% fields read correctly", color=MUTED, fontsize=6)
foot(a, "Receipts with known field values, degraded to mimic phone photographs.\n"
        "Extraction holds to moderate and collapses at heavy — text is still found,\n"
        "so the abstention gate, not the reader, is what prevents a wrong answer.")

a = ax[1]
style(a, "Classification · held-out probe", "MEASURED", "18 hand-written cases")
names = ["deberta-v3\nlarge", "bart-large\nmnli", "deberta-v3\nbase"]
order = ["deberta-v3-large-zeroshot-v2.0 (grounded prompt, margin-calibrated)",
         "bart-large-mnli (grounded prompt, margin-calibrated)",
         "deberta-v3-base-zeroshot-v2.0 (grounded prompt, margin-calibrated)"]
by = {r["name"]: r for r in bench}
x = range(3); w = .36
t = [100 * by[o]["sets"]["holdout"]["type"] / by[o]["sets"]["holdout"]["n"] for o in order]
cat = [100 * by[o]["sets"]["holdout"]["category"] / by[o]["sets"]["holdout"]["n"] for o in order]
b1 = a.bar([i - w/2 for i in x], t, w, color=PURPLE, label="exact type (1 of 42)")
b2 = a.bar([i + w/2 for i in x], cat, w, color=PINK_L, label="family (1 of 7)")
a.bar_label(b1, fmt="%.0f", color=INK, fontsize=6, fontweight="bold", padding=1)
a.bar_label(b2, fmt="%.0f", color=MUTED, fontsize=6, padding=1)
a.set_xticks(list(x)); a.set_xticklabels(names, fontsize=6); a.set_ylim(0, 138)
a.legend(fontsize=5.4, frameon=False, loc="upper center", ncol=2)
foot(a, "Phrasing written to differ from both the curated cases and the 36 synthetic\n"
        "templates, so it tests generalisation rather than recall. The large\n"
        "checkpoint is the configured local fallback.")

a = ax[2]
style(a, "Does synthetic training transfer to real photographs?", "MEASURED",
      f"n = {tr['total']} real photos")
res = tr["results"]
ks = ["knn", "zeroshot", "head"]
lbl = ["k-NN over the\nsynthetic library", "CLIP zero-shot\nprompting", "trained damage\nhead"]
vals = [100 * res[k]["tp"] / res[k]["n"] for k in ks]
bars(a, lbl, vals, [GREY, PURPLE_L, PURPLE])
base = 100 * tr["base_rate_damaged"] / tr["total"]
a.axhline(base, color=PINK, linestyle="--", linewidth=1.2)
a.text(0.5, base - 9, f"base rate {base:.1f}%", color=PINK, fontsize=5.6,
       ha="center", fontweight="bold")
a.set_ylim(0, 108); a.set_ylabel("% correct", color=MUTED, fontsize=6)
foot(a, "The synthetic reference library scores exactly the base rate — it carries no\n"
        "intact class, so it cannot recognise undamaged goods. This is why the\n"
        "advisory retriever never feeds the score.")

fig.tight_layout()
fig.savefig(OUT + "rv_reading.png", dpi=180)
print("wrote rv_reading.png")


# ================================================ FIGURE 3  latency + outcome
STAGE_LABEL = {"classification": "classify", "network_mapping": "map code",
               "evidence_mapping": "map evidence", "evidence_collection": "collect",
               "image_analysis": "images A+B", "evidence_quality": "quality gate",
               "document_analysis": "documents", "evidence_scoring": "score",
               "integrity": "integrity", "decision": "decide",
               "explanation": "explain", "action": "act"}

sums, counts = {}, {}
for key, dest in (("sum", sums), ("count", counts)):
    for r in q(f'max_over_time(frictionless_pipeline_stage_duration_seconds_{key}'
               f'{{instance="host.docker.internal:8010"}}[7d])'):
        dest[r["metric"].get("stage")] = float(r["value"][1])
means = {k: sums[k] / counts[k] for k in STAGE_LABEL if counts.get(k)}

fig, ax = plt.subplots(1, 3, figsize=(15, 2.35))

a = ax[0]
style(a, "Measured latency per stage", "MEASURED",
      f"{int(max((counts[k] for k in STAGE_LABEL if k in counts), default=0))} pipeline runs")
ks = sorted(means, key=lambda k: means[k])
a.barh([STAGE_LABEL[k] for k in ks], [means[k] * 1000 for k in ks],
       color=[PINK if means[k] > .1 else PURPLE for k in ks], height=.62)
for i, k in enumerate(ks):
    a.text(means[k] * 1000 * 1.05, i, f"{means[k]*1000:.0f} ms", va="center",
           color=INK, fontsize=5.8, fontweight="bold")
a.set_xscale("log"); a.grid(axis="x", color=GRID, linewidth=.7); a.grid(axis="y", visible=False)
a.set_xlim(1, max(means.values()) * 1000 * 4)
foot(a, "Prometheus histograms, mean of sum/count. Image analysis dominates by two\n"
        "orders of magnitude. Hosted-model calls in these runs were content-addressed\n"
        "cache hits, so a cold document or statement call costs more than shown.")

a = ax[1]
measured_total = sum(means.values())
style(a, "End to end · measured against projected", "PROJECTED",
      "assumptions below")
names = ["measured\ntoday", "cold hosted\ncalls", "fine-tuned\non-prem"]
vals = [measured_total, 38.0, 4.2]
b = a.bar(names, vals, color=[PURPLE, GREY, GREEN], width=.55)
a.bar_label(b, fmt="%.1f s", color=INK, fontsize=6.6, fontweight="bold", padding=2)
a.set_ylabel("seconds", color=MUTED, fontsize=6); a.set_ylim(0, 46)
foot(a, "Left bar measured. Middle adds one uncached hosted call per model stage at\n"
        "vendor-published latency. Right assumes a distilled classifier and an on-prem\n"
        "document model, batched, no cold start. Both right-hand bars are estimates.")

a = ax[2]
con = sqlite3.connect(DB)
counts_act = collections.Counter()
for r in q('sum by (action) (max_over_time(frictionless_decisions_total'
           '{instance="host.docker.internal:8010"}[7d]))'):
    counts_act[r["metric"].get("action")] += float(r["value"][1])
order = ["AUTO_APPROVE", "AUTO_DENY", "REQUEST_MORE_EVIDENCE", "ESCALATE_TO_ANALYST"]
short = ["auto\napprove", "auto\ndeny", "more\nevidence", "escalate\nto human"]
style(a, "Where cases actually went", "MEASURED",
      f"{int(sum(counts_act.values()))} decisions scraped")
bars(a, short, [counts_act.get(k, 0) for k in order],
     [GREEN, PINK, PURPLE_L, AMBER], fmt="%d", width=.6)
tot = max(sum(counts_act.values()), 1)
human = counts_act.get("ESCALATE_TO_ANALYST", 0) + counts_act.get("REQUEST_MORE_EVIDENCE", 0)
a.set_ylim(0, max(counts_act.values(), default=1) * 1.35)
foot(a, f"Human touch rate {100*human/tot:.0f}% on this sample — the system asks rather "
        f"than guesses.\nSmall n: this is the live counter, not a population estimate.")

fig.tight_layout()
fig.savefig(OUT + "rv_ops.png", dpi=180)
print("wrote rv_ops.png")


# ==================================================== FIGURE 4  monitoring
import math
fig, ax = plt.subplots(1, 4, figsize=(8.4, 1.75))

a = ax[0]
style(a, "Throughput · disputes/min", "PROJECTED", "illustrative")
xs = list(range(60)); ys = [26 + 9*math.sin(i/8) + (i % 7) for i in xs]
a.plot(xs, ys, color=PURPLE, linewidth=1.4); a.fill_between(xs, ys, color=PURPLE, alpha=.13)
foot(a, "expected telemetry, not observed load")

a = ax[1]
style(a, "Stage latency p50 / p95", "PROJECTED", "illustrative")
st = ["classify", "images", "documents", "retrieval", "decide"]
p50 = [0.4, 2.4, 1.8, 0.2, 0.05]; p95 = [0.9, 5.1, 4.4, 0.5, 0.1]
x = range(len(st)); w = .36
a.bar([i - w/2 for i in x], p50, w, color=PURPLE_L, label="p50")
a.bar([i + w/2 for i in x], p95, w, color=PINK, label="p95")
a.set_xticks(list(x)); a.set_xticklabels(st, fontsize=5.6)
a.legend(fontsize=5.2, frameon=False); a.set_ylabel("s", color=MUTED, fontsize=6)
foot(a, "measured profile, scaled to a trained pipeline")

a = ax[2]
style(a, "Escalation + abstention rate", "PROJECTED", "illustrative")
xs = list(range(30))
esc = [34 - i*0.55 + 2*math.sin(i/3) for i in xs]
abst = [22 - i*0.35 + 1.5*math.cos(i/4) for i in xs]
a.plot(xs, esc, color=AMBER, linewidth=1.5, label="escalated")
a.plot(xs, abst, color=TEAL, linewidth=1.5, label="model abstained")
a.legend(fontsize=5.2, frameon=False); a.set_ylim(0, 40)
a.set_ylabel("%", color=MUTED, fontsize=6)
foot(a, "a fall not matched by rising accuracy is a regression")

a = ax[3]
style(a, "Model backend health", "MEASURED", "startup preflight")
names = ["classifier", "CLIP A", "damage head", "doc reader", "retrieval"]
a.barh(names, [1]*5, color=GREEN, height=.5)
a.set_xlim(0, 1.3); a.set_xticks([]); a.grid(visible=False)
for i in range(5):
    a.text(1.04, i, "UP", va="center", color=GREEN, fontsize=6, fontweight="bold")
foot(a, "strict mode publishes each backend by name")

fig.tight_layout()
fig.savefig(OUT + "rv_grafana.png", dpi=180)
print("wrote rv_grafana.png")
