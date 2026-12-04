"""Illustration for the talk's experiment slide: the true curve, what the method sees, and the four fits.

Writes figures/experiment_setup.png. Same single sample as plot_true_curve.py
(1,000 points, seed 4). This is a picture of the setup, not a result.
Also prints each model's exact average error at 1,000 points (wrv_sim.exact_risk).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import wrv_sim as w

M, SEED = 1000, 4
x = np.linspace(0, 1, 2000)
B = w.basis(x)
f = B @ w.THETA
rng = np.random.default_rng(SEED)
X = rng.random(M)
Y = w.basis(X) @ w.THETA + rng.choice([-1.0, 1.0], M)
theta_hat = (Y[:, None] * w.basis(X)).mean(0)
fit = lambda J: B[:, :J] @ theta_hat[:J]
INK, RED, BLUE, AMBER, GRAY = "#14213D", "#CC0033", "#1F77B4", "#D98E04", "#6b6b6b"
models = [("too simple", 0.2, AMBER, "-", 2.0), ("right size", 1 / 3, BLUE, "-", 2.4),
          ("slightly too complex", 0.4, RED, "--", 2.0), ("much too complex", 0.5, GRAY, "-", 1.3)]

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
ax[0].plot(x, f, color=INK, lw=2.6)
ax[0].set_title("1. The true curve I chose", fontsize=15, fontweight="bold", loc="left", pad=24)
ax[0].text(0, 1.03, "known only to me, so errors can be measured", transform=ax[0].transAxes, fontsize=11.5, color="#444444")
ax[1].scatter(X, Y, s=7, color="#8f99ab", alpha=0.6)
ax[1].set_title("2. What the method sees", fontsize=15, fontweight="bold", loc="left", pad=24)
ax[1].text(0, 1.03, "1,000 points: the curve plus noise of +1 or −1", transform=ax[1].transAxes, fontsize=11.5, color="#444444")
ax[2].scatter(X, Y, s=5, color="#c3c9d3", alpha=0.35, zorder=1)
ax[2].plot(x, f, color=INK, lw=1.4, alpha=0.9, zorder=2, label="true curve")
for name, a, c, ls, lw in models:
    J = int(w.sizes(M, a))
    ax[2].plot(x, fit(J), color=c, lw=lw, ls=ls, zorder=3, label="%d terms: %s" % (J, name))
    print("%-22s %3d terms   exact average error %.4f   error on this sample %.4f"
          % (name, J, w.exact_risk(M, a), ((fit(J) - f) ** 2).mean()))
ax[2].set_title("3. The four models fitted to those points", fontsize=15, fontweight="bold", loc="left", pad=24)
ax[2].text(0, 1.03, "a good fit runs through the middle of the two bands", transform=ax[2].transAxes, fontsize=11.5, color="#444444")
ax[2].legend(fontsize=10.5, loc="upper center", frameon=False, ncol=1, bbox_to_anchor=(0.47, 1.0))
for a in ax:
    a.set_ylim(-2.3, 4.6)
    a.set_xlabel("x", fontsize=12)
    a.spines[["top", "right"]].set_visible(False)
    a.grid(alpha=0.25)
    a.tick_params(labelsize=10)
ax[0].set_ylabel("y", fontsize=12, rotation=0, labelpad=10)
fig.tight_layout()
fig.savefig("figures/experiment_setup.png", dpi=300, facecolor="white")
