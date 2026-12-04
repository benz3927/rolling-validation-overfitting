"""Plain-label selection plot used on the slides (slides/talk_plot.png).

Reads summary.json (written by plot_results.py). Shows, for weight xi = 1, how often
rolling validation picks the right-size model against each of the three other models.

Usage (from the repository root): python3 slides/plot_talk_figure.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = json.load(open(os.path.join(ROOT, "summary.json")))
n = S["n"]
C = S["comparisons"]
RED, DARK, MID = "#CC0033", "#5c5c5c", "#9a9a9a"

fig, ax = plt.subplots(figsize=(6.3, 4.025))
hard = C["opt_vs_over40_xi1"]
ax.fill_between(n, hard["ci_lo"], hard["ci_hi"], color=RED, alpha=0.13, lw=0)
ax.plot(n, C["opt_vs_under20_xi1"]["p_correct"], color=MID, lw=1.8, label="a too simple model (the known case)")
ax.plot(n, C["opt_vs_over50_xi1"]["p_correct"], color=DARK, lw=1.8, ls="--", label="a much too complex model")
ax.plot(n, hard["p_correct"], color=RED, lw=2.8, marker="o", ms=5, label="a slightly too complex model (the open case)")
ax.axhline(0.5, color=MID, lw=1, ls="--")
ax.text(n[0], 0.512, "50% = a coin flip", color="#777777", fontsize=10)
ax.text(n[0] * 1.13, hard["p_correct"][0] - 0.03, "%.0f%%" % (100 * hard["p_correct"][0]), color=RED, fontsize=13, fontweight="bold")
ax.text(n[-1] * 0.61, hard["p_correct"][-1] - 0.058, "%.0f%%" % (100 * hard["p_correct"][-1]), color=RED, fontsize=13, fontweight="bold")
ax.set_xscale("log")
ax.set_xticks([1000, 10000, 100000])
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "{:,.0f}".format(v)))
ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
ax.set_ylim(0.46, 1.04)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%.0f%%" % (100 * v)))
ax.set_xlabel("Number of data points", fontsize=12)
ax.set_ylabel("Correct model choices\n(share of %d simulated runs)" % S["reps"], fontsize=11)
ax.set_title("How often validation picks the right-size model", fontsize=12, loc="left")
ax.tick_params(labelsize=11)
ax.grid(alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
h, l = ax.get_legend_handles_labels()
order = [2, 1, 0]
ax.legend([h[i] for i in order], [l[i] for i in order], title="When the other choice is:", loc="lower right",
          bbox_to_anchor=(1.0, 0.07), frameon=False, fontsize=9.5, title_fontsize=9.5, alignment="left")
fig.tight_layout()
out = os.path.join(ROOT, "slides", "talk_plot.png")
fig.savefig(out, dpi=400, facecolor="white")
print("wrote", out)
