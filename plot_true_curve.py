"""Illustration: the true curve of the main simulation, one noisy sample, and fits of four sizes.

Writes figures/true_curve_and_fits.png. One sample of 1,000 points with a fixed seed;
this is a picture of the setup, not a result.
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


def fit(J):
    return w.matmul(B[:, :J], theta_hat[:J])


sizes = [("underfit (%d terms)", int(w.sizes(M, 0.2)), "#D98E04", "--"),
         ("rate-optimal size (%d terms)", int(w.sizes(M, 1 / 3)), "#1F77B4", "-"),
         ("mild overfit (%d terms)", int(w.sizes(M, 0.4)), "#CC0033", "-"),
         ("heavy overfit, illustration only (%d terms)", 120, "#8a8a8a", ":")]

fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
ax[0].plot(x, f, color="#14213D", lw=2.2)
ax[0].set_title("The true curve f(x) used in the simulation", fontsize=12)
ax[1].scatter(X, Y, s=5, color="#9aa4b5", alpha=0.55, label="1,000 data points: f(x) ± 1")
ax[1].plot(x, f, color="#14213D", lw=2.2, label="true curve (for the reader; the method sees only the points)")
ax[1].set_title("What the method actually sees", fontsize=12)
ax[1].legend(fontsize=8.5, loc="upper center")
ax[1].set_ylim(-2.4, 4.6)
ax[2].plot(x, f, color="#14213D", lw=2.6, label="true curve")
for name, J, c, ls in sizes:
    ax[2].plot(x, fit(J), color=c, lw=1.5 if J < 100 else 1.0, ls=ls, label=name % J)
    print("%-46s integrated squared error %.4f" % (name % J, ((fit(J) - f) ** 2).mean()))
ax[2].set_title("Fits from those 1,000 points", fontsize=12)
ax[2].legend(fontsize=8.5, loc="upper center", ncol=2)
lo, hi = ax[0].get_ylim()
ax[2].set_ylim(lo - 1.4, hi + 2.6)
for a in ax:
    a.set_xlabel("x")
    a.spines[["top", "right"]].set_visible(False)
    a.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("figures/true_curve_and_fits.png", dpi=300)
