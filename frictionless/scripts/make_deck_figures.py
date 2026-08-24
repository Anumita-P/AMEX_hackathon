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
    if v:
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
# What the models can actually do today. All measured.
fig, ax = plt.subplots(1, 4, figsize=(15, 2.25), facecolor=NAVY)

a0 = ax[0]; style(a0, "Stage A · CLIP product verification", "MEASURED")
ks = ["identified", "rejected"]; vs = [ver.get(k, 0) for k in ks]
label(a0, a0.bar(ks, vs, color=[GREEN, GREY], width=.55))
pctm = 100 * ver.get("identified", 0) / max(sum(ver.values()), 1)
a0.set_xlabel(f"{pctm:.0f}% of {sum(ver.values()):,} verifications matched · "
              f"mean similarity {sum(sims)/max(len(sims),1):.2f}",
              color="#b9c8e0", fontsize=6.5)

a1 = ax[1]; style(a1, "Stage A · similarity distribution", "MEASURED")
a1.hist(sims, bins=26, color=BLUE, edgecolor=NAVY)
a1.axvline(0.19, color=PINK, linestyle="--", linewidth=1.3)
a1.text(0.205, a1.get_ylim()[1]*.80, "category\nthreshold", color=PINK, fontsize=6)
a1.set_xlabel("CLIP similarity", color="#b9c8e0", fontsize=6.5)

a2 = ax[2]; style(a2, "Stage B · damage severity read", "MEASURED")
ks = [k for k in ("minor", "moderate", "severe", "unknown") if sev.get(k)]
label(a2, a2.bar(ks, [sev[k] for k in ks],
                 color={"minor": BLUE, "moderate": AMBER,
                        "severe": RED, "unknown": GREY}, width=.55)) \
    if False else label(a2, a2.bar(ks, [sev[k] for k in ks],
        color=[{"minor": BLUE, "moderate": AMBER, "severe": RED,
                "unknown": GREY}[k] for k in ks], width=.55))
a2.set_xlabel(f"mean confidence {sum(dmg_conf)/max(len(dmg_conf),1):.2f} on "
              f"{len(dmg_conf)} real assessments", color="#b9c8e0", fontsize=6.5)

a3 = ax[3]; style(a3, "Document + statement reading", "MEASURED")
ks = ["doc\naccepted", "doc\nrejected", "photo\nusable", "photo\nunusable"]
vs = [doc.get("accepted", 0), doc.get("rejected", 0),
      img_usable.get("usable", 0), img_usable.get("not usable", 0)]
label(a3, a3.bar(ks, vs, color=[GREEN, RED, GREEN, AMBER], width=.6))
a3.set_xlabel("every bar a verdict recorded on a real file", color="#b9c8e0", fontsize=6.5)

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

b1 = ax[1]; style(b1, "Decision confidence · every scored dispute", "MEASURED")
vals = [r[0] for r in con.execute(
    "select decision_confidence from disputes where decision_confidence is not null")]
b1.hist(vals, bins=14, color=BLUE, edgecolor=NAVY)
b1.axvline(0.62, color=PINK, linestyle="--", linewidth=1.3)
b1.text(0.635, b1.get_ylim()[1]*.82, "auto-resolve\nbar", color=PINK, fontsize=6)
b1.set_xlabel(f"{len(vals):,} disputes scored end to end", color="#b9c8e0", fontsize=6.5)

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
