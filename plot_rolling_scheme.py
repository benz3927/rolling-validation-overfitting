"""Diagram for the talk: how rolling validation uses the data, one point at a time.

Writes figures/rolling_scheme.png. A schematic with 10 points, not a result.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BLUE, RED, GRAY, INK = "#1F77B4", "#CC0033", "#E3E6EA", "#222222"
N, STEPS = 10, [4, 5, 6, 7]

fig, ax = plt.subplots(figsize=(7.2, 2.5))
for r, i in enumerate(STEPS):
    y = len(STEPS) - 1 - r
    for j in range(1, N + 1):
        c = BLUE if j < i else RED if j == i else GRAY
        ax.add_patch(Rectangle((j, y + 0.12), 0.84, 0.72, facecolor=c, edgecolor="white", lw=1.5))
        if j == i:
            ax.text(j + 0.42, y + 0.48, "?", ha="center", va="center", color="white", fontsize=12, fontweight="bold")
    ax.text(0.75, y + 0.48, "step %d" % (r + 1), ha="right", va="center", fontsize=11, color=INK)
ax.text(N / 2 + 1, -0.42, "data points, in the order they arrive  →", ha="center", va="center", fontsize=10.5, color="#555555")
handles = [Rectangle((0, 0), 1, 1, facecolor=BLUE), Rectangle((0, 0), 1, 1, facecolor=RED), Rectangle((0, 0), 1, 1, facecolor=GRAY)]
ax.legend(handles, ["used to fit the model", "predicted, then scored", "not seen yet"], loc="upper center",
          bbox_to_anchor=(0.5, 1.22), ncol=3, frameon=False, fontsize=10.5, handlelength=1.1, columnspacing=1.6)
ax.set_xlim(-0.6, N + 1.1)
ax.set_ylim(-0.75, len(STEPS) + 0.1)
ax.axis("off")
fig.tight_layout()
fig.savefig("figures/rolling_scheme.png", dpi=300, facecolor="white")
