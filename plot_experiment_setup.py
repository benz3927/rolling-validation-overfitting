"""Illustration for the talk's experiment slide: the true curve and what the method sees.

Writes figures/experiment_setup.png. Same single sample as plot_true_curve.py
(1,000 points, seed 4). This is a picture of the setup, not a result.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import wrv_sim as w

M, SEED = 1000, 4
x = np.linspace(0, 1, 2000)
f = w.basis(x) @ w.THETA
rng = np.random.default_rng(SEED)
X = rng.random(M)
Y = w.basis(X) @ w.THETA + rng.choice([-1.0, 1.0], M)
INK = "#14213D"

fig, ax = plt.subplots(1, 2, figsize=(9.2, 4.3), sharey=True)
ax[0].plot(x, f, color=INK, lw=2.6)
ax[0].set_title("The true curve I chose", fontsize=15, fontweight="bold", loc="left", pad=24)
ax[0].text(0, 1.03, "known only to me, so errors can be measured", transform=ax[0].transAxes, fontsize=11.5, color="#444444")
ax[1].scatter(X, Y, s=7, color="#8f99ab", alpha=0.6)
ax[1].set_title("What the method sees", fontsize=15, fontweight="bold", loc="left", pad=24)
ax[1].text(0, 1.03, "1,000 points: the curve plus noise of +1 or −1", transform=ax[1].transAxes, fontsize=11.5, color="#444444")
for a in ax:
    a.set_ylim(-2.3, 4.2)
    a.set_xlabel("x", fontsize=12)
    a.spines[["top", "right"]].set_visible(False)
    a.grid(alpha=0.25)
    a.tick_params(labelsize=10)
ax[0].set_ylabel("y", fontsize=12, rotation=0, labelpad=10)
fig.tight_layout()
fig.savefig("figures/experiment_setup.png", dpi=300, facecolor="white")
