"""Illustration for the talk's experiment slide: the true curve, what the method sees,
and each of the four models fitted to the same points, with its exact average error.

Writes figures/experiment_setup.png. Same single sample as plot_true_curve.py
(1,000 points, seed 4). The curves are a picture of the setup, not a result.
The error under each small panel is the exact average error at 1,000 points
(wrv_sim.exact_risk), not the error on this one sample.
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
INK, RED, BLUE, AMBER, GRAY = "#14213D", "#CC0033", "#1F77B4", "#D98E04", "#6b6b6b"
models = [("too simple", 0.2, AMBER), ("right size", 1 / 3, BLUE),
          ("slightly too complex", 0.4, RED), ("much too complex", 0.5, GRAY)]

fig = plt.figure(figsize=(15, 4.7))
gs = fig.add_gridspec(2, 4, width_ratios=[1.15, 1.15, 0.9, 0.9], hspace=0.62, wspace=0.16)
a0 = fig.add_subplot(gs[:, 0])
a1 = fig.add_subplot(gs[:, 1], sharey=a0)
a0.plot(x, f, color=INK, lw=2.6)
a0.set_title("1. The true curve I chose", fontsize=14.5, fontweight="bold", loc="left", pad=22)
a0.text(0, 1.025, "known only to me, so errors can be measured", transform=a0.transAxes, fontsize=11, color="#444444")
a1.scatter(X, Y, s=7, color="#8f99ab", alpha=0.6)
a1.set_title("2. What the method sees", fontsize=14.5, fontweight="bold", loc="left", pad=22)
a1.text(0, 1.025, "1,000 points: the curve plus noise of +1 or −1", transform=a1.transAxes, fontsize=11, color="#444444")
for a in (a0, a1):
    a.set_ylim(-2.3, 3.6)
    a.set_xlabel("x", fontsize=11)
    a.spines[["top", "right"]].set_visible(False)
    a.grid(alpha=0.25)
    a.tick_params(labelsize=9.5)
plt.setp(a1.get_yticklabels(), visible=False)
for k, (name, a, c) in enumerate(models):
    J = int(w.sizes(M, a))
    ax = fig.add_subplot(gs[k // 2, 2 + k % 2])
    ax.scatter(X, Y, s=3, color="#c3c9d3", alpha=0.35, zorder=1)
    ax.plot(x, f, color=INK, lw=1.2, zorder=2)
    ax.plot(x, fit(J), color=c, lw=2.2, zorder=3)
    ax.set_title("%d terms: %s" % (J, name), fontsize=12, fontweight="bold", loc="left", color=c, pad=16)
    ax.text(0, 1.03, "average error %.3f" % w.exact_risk(M, a), transform=ax.transAxes, fontsize=10.5, color="#444444")
    ax.set_ylim(-2.3, 3.6); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    print("%-22s %3d terms   exact average error %.4f" % (name, J, w.exact_risk(M, a)))
fig.text(0.735, 0.985, "3. Each model fitted to those points", fontsize=14.5, fontweight="bold", ha="center", va="top")
fig.subplots_adjust(left=0.035, right=0.995, top=0.80, bottom=0.11)
fig.savefig("figures/experiment_setup.png", dpi=300, facecolor="white")
