"""Illustration for the talk's opening slide: what underfitting, overfitting and the hard case look like.
All four model sizes are the ones compared in the experiment.

Writes figures/overfitting_intro.png. Same single sample as plot_true_curve.py
(1,000 points, seed 4). This is a picture of the setup, not a result.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import wrv_sim as w

M, SEED = 1000, 4
x = np.linspace(0, 1, 2000)
B = w.basis(x)
f = w.matmul(B, w.THETA)
rng = np.random.default_rng(SEED)
X = rng.random(M)
Y = w.matmul(w.basis(X), w.THETA) + rng.choice([-1.0, 1.0], M)
theta_hat = (Y[:, None] * w.basis(X)).mean(0)
fit = lambda J: w.matmul(B[:, :J], theta_hat[:J])

J_under, J_opt, J_mild, J_over = (int(w.sizes(M, a)) for a in (0.2, 1 / 3, 0.4, 0.5))
INK, RED, BLUE, AMBER, GRAY = "#14213D", "#CC0033", "#1F77B4", "#D98E04", "#6b6b6b"

fig, ax = plt.subplots(1, 3, figsize=(15, 3.1), sharey=True)
panels = [
    ("Too simple: %d terms" % J_under, "too few terms to follow the shape", [(fit(J_under), AMBER, 2.4, "-")]),
    ("Much too complex: %d terms" % J_over, "wiggles that follow the noise", [(fit(J_over), GRAY, 1.8, "-")]),
    ("The hard case: %d terms vs %d terms" % (J_opt, J_mild), "the two fitted curves almost coincide",
     [(fit(J_opt), BLUE, 2.4, "-"), (fit(J_mild), RED, 2.0, "--")]),
]
for a, (title, sub, curves) in zip(ax, panels):
    a.scatter(X, Y, s=4, color="#b9c0cc", alpha=0.45, zorder=1)
    a.plot(x, f, color=INK, lw=1.6, alpha=0.9, zorder=2)
    for y, c, lw, ls in curves:
        a.plot(x, y, color=c, lw=lw, ls=ls, zorder=3)
    if len(curves) == 2:
        from matplotlib.lines import Line2D
        a.legend([Line2D([], [], color=BLUE, lw=2.4), Line2D([], [], color=RED, lw=2.0, ls="--")],
                 ["%d terms: the right size" % J_opt, "%d terms: slightly too complex" % J_mild],
                 loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=12, handlelength=2.2, labelcolor="linecolor")
    a.set_title(title, fontsize=15, fontweight="bold", loc="left", pad=22)
    a.text(0, 1.03, sub, transform=a.transAxes, fontsize=12, color="#444444")
    a.set_ylim(-2.3, 4.2)
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
ax[0].text(0.5, -0.07, "gray dots: data      dark line: true curve", transform=ax[0].transAxes, ha="center", fontsize=11, color="#555555")
fig.tight_layout()
fig.savefig("figures/overfitting_intro.png", dpi=300, facecolor="white")
print(J_under, J_opt, J_mild, J_over)
