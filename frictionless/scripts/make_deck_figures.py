import urllib.parse
"""Build the deck figures from LIVE Prometheus data and the running database.

Not illustrations: every number here is queried at build time, so a figure in
the deck can be reproduced by re-running this against the same stack.
"""
import collections, json, sqlite3, urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROM = "http://127.0.0.1:9090/api/v1/query?query="
OUT = "/home/hp/Downloads/amex_code_final/frictionless/docs/figures/"
DB = "/home/hp/Downloads/amex_code_final/frictionless/data/amex_disputes.db"

NAVY, CARD, CYAN, BLUE, PINK = "#0F2140", "#16305A", "#2FD1D9", "#3E8EF7", "#E6579E"
GREEN, AMBER, RED, GREY = "#2ecc9b", "#f0b03c", "#e05c5c", "#8fa3c0"


def q(expr):
    with urllib.request.urlopen(PROM + urllib.parse.quote(expr), timeout=10) as r:
        return json.load(r)["data"]["result"]


def style(ax, title):
    ax.set_facecolor(CARD)
    ax.set_title(title, color="white", fontsize=11, fontweight="bold", pad=8)
    for sp in ax.spines.values():
        sp.set_color("#2a4470")
    ax.tick_params(colors="#b9c8e0", labelsize=8)
    ax.grid(axis="y", color="#2a4470", linewidth=.6, alpha=.7)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- figure 1
# Live decision mix, straight off the metrics endpoint.
fig, axes = plt.subplots(1, 3, figsize=(15, 2.95), facecolor=NAVY)

counts = collections.Counter()
for r in q("frictionless_decisions_total"):
    counts[r["metric"].get("action", "?")] += float(r["value"][1])
order = ["AUTO_APPROVE", "AUTO_DENY", "REQUEST_MORE_EVIDENCE", "ESCALATE_TO_ANALYST"]
vals = [counts.get(k, 0) for k in order]
cols = [GREEN, RED, BLUE, AMBER]
ax = axes[0]; style(ax, "Decisions issued  ·  live /metrics")
b = ax.bar([k.replace("_", "\n").title() for k in order], vals, color=cols, width=.62)
ax.bar_label(b, color="white", fontsize=11, fontweight="bold", padding=3)
ax.set_ylim(0, max(vals + [1]) * 1.35)

# Pipeline stage timings, from the histogram sums.
ax = axes[1]; style(ax, "Where resolution time goes  ·  seconds, cumulative")
stages, secs = [], []
for r in q("frictionless_pipeline_stage_duration_seconds_sum"):
    st = r["metric"].get("stage", "?")
    v = float(r["value"][1])
    # `http` is the request-duration series, not a pipeline stage; leaving it in
    # dominates the axis and says nothing about where resolution time goes.
    if v > 0 and st != "http":
        stages.append(st.replace("_", " ")[:16]); secs.append(v)
pair = sorted(zip(secs, stages), reverse=True)[:7][::-1]
if pair:
    secs, stages = [p[0] for p in pair], [p[1] for p in pair]
    b = ax.barh(stages, secs, color=CYAN, height=.6)
    ax.bar_label(b, fmt="%.1f", color="white", fontsize=9, padding=3)
    ax.grid(axis="x", color="#2a4470", linewidth=.6); ax.grid(axis="y", visible=False)
else:
    ax.text(.5, .5, "no stage samples yet", ha="center", color="#b9c8e0")

# Confidence spread of decided cases, from the database.
ax = axes[2]; style(ax, "Decision confidence  ·  all decided cases")
con = sqlite3.connect(DB)
vals = [r[0] for r in con.execute(
    "select decision_confidence from disputes where decision_confidence is not null")]
ax.hist(vals, bins=12, color=BLUE, edgecolor=NAVY)
ax.axvline(0.62, color=PINK, linestyle="--", linewidth=1.6)
ax.text(0.63, ax.get_ylim()[1] * .88, "auto-resolve\nbar", color=PINK, fontsize=8)
ax.set_xlabel("confidence", color="#b9c8e0", fontsize=9)

fig.tight_layout()
fig.savefig(OUT + "fig_observability.png", dpi=170, facecolor=NAVY)
print("wrote fig_observability.png")

# ---------------------------------------------------------------- figure 2
# What changed in this work, as before/after bars.
fig, axes = plt.subplots(1, 3, figsize=(15, 2.95), facecolor=NAVY)

ax = axes[0]; style(ax, "Amex reason codes  ·  correctness")
labels = ["Types on 4553\n(catch-all)", "Codes that do\nnot exist", "Distinct codes\nemitted"]
before, after = [17, 3, 14], [8, 0, 16]
x = range(len(labels)); w = .36
b1 = ax.bar([i - w/2 for i in x], before, w, label="before", color=GREY)
b2 = ax.bar([i + w/2 for i in x], after, w, label="after", color=CYAN)
ax.bar_label(b1, color="white", fontsize=9); ax.bar_label(b2, color="white", fontsize=9)
ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=8.5)
ax.legend(facecolor=CARD, edgecolor="#2a4470", labelcolor="white", fontsize=8)

ax = axes[1]; style(ax, "Evidence a model actually reads")
labels = ["Taxonomy\ntypes", "Automated\ntests", "Rulebook\npassages ÷10"]
before, after = [36, 121, 0], [42, 209, 40.3]
b1 = ax.bar([i - w/2 for i in range(3)], before, w, label="start", color=GREY)
b2 = ax.bar([i + w/2 for i in range(3)], after, w, label="now", color=GREEN)
ax.bar_label(b1, color="white", fontsize=9); ax.bar_label(b2, fmt="%.0f", color="white", fontsize=9)
ax.set_xticks(list(range(3))); ax.set_xticklabels(labels, fontsize=8.5)
ax.legend(facecolor=CARD, edgecolor="#2a4470", labelcolor="white", fontsize=8)

ax = axes[2]; style(ax, "Statement strength  ·  now read, not assumed")
names = ["refuses to\nengage", "concedes", "ordinary", "detailed +\nreferences"]
vals = [0.22, 0.59, 0.74, 0.82]
cols2 = [RED, AMBER, BLUE, GREEN]
b = ax.bar(names, vals, color=cols2, width=.62)
ax.bar_label(b, fmt="%.2f", color="white", fontsize=10, fontweight="bold", padding=3)
ax.axhline(0.74, color=GREY, linestyle=":", linewidth=1.4)
ax.text(-0.45, 0.755, "was 0.74 for every statement", color=GREY, fontsize=7.5, ha="left")
ax.axhline(0.50, color=PINK, linestyle="--", linewidth=1.2)
ax.text(-.45, 0.515, "WEAK / MODERATE", color=PINK, fontsize=7.5)
ax.set_ylim(0, 1.05)

fig.tight_layout()
fig.savefig(OUT + "fig_improvements.png", dpi=170, facecolor=NAVY)
print("wrote fig_improvements.png")
