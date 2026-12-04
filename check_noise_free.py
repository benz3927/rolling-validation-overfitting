"""Tests for the weaker Step 1 condition (no lower bound on noise variance).
(1) Trig-pair identity: V_{2k-1}+V_{2k} = 2 E[Y^2] - theta_{2k-1}^2 - theta_{2k}^2.
(2) Noise-free simulation (Y = f0(X) exactly): does wRV still pick opt over over40?"""
import numpy as np, wrv_sim as w
EY2 = (w.F0_GRID**2).mean() + w.SIGMA**2
k = np.arange(1, w.J_CAP//2)
lhs = w.V[2*k-1] + w.V[2*k]; rhs = 2*EY2 - w.THETA[2*k-1]**2 - w.THETA[2*k]**2
print("(1) pair identity, max abs error over %d pairs: %.2e" % (len(k), np.abs(lhs-rhs).max()))

n, burn, reps = 20000, 100, 200
ms = np.arange(burn, n)                       # training size m; scored point index m (0-based)
Jg = w.sizes(ms, 1/3).astype(int); Jh = w.sizes(ms, 0.4).astype(int); Jmax = Jh.max()
mask_g = np.arange(Jmax)[None, :] < Jg[:, None]; mask_h = np.arange(Jmax)[None, :] < Jh[:, None]
V0 = (w.F0_GRID[:, None]**2 * w.PHI_GRID**2).mean(0) - w.THETA**2          # noise-free V_j
print("    noise-free: E[Y^2]=%.3f, min V_j=%.4f, mean V_j over j<%d: %.3f" % ((w.F0_GRID**2).mean(), V0.min(), Jmax, V0[:Jmax].mean()))
rng = np.random.default_rng(11); cps = [1000, 3000, 10000, 20000]; wins = {(xi, c): 0 for xi in (0, 1, 2) for c in cps}
for r in range(reps):
    X = rng.random(n); B = w.basis(X); Y = w.matmul(B, w.THETA)                      # no noise
    P = B[:, :Jmax]; th = np.cumsum(Y[:, None] * P, 0)[ms-1] / ms[:, None]   # coefficients from first m points
    pred = th * P[ms]; eg = ((pred*mask_g).sum(1) - Y[ms])**2; eh = ((pred*mask_h).sum(1) - Y[ms])**2
    for xi in (0, 1, 2):
        d = np.cumsum((ms+1.0)**xi * (eh - eg))
        for c in cps: wins[(xi, c)] += d[c-burn-1] > 0
print("(2) noise-free P(wRV picks opt over over40), %d trajectories:" % reps)
for xi in (0, 1, 2): print("    xi=%d: " % xi + "  ".join("n=%d: %.3f" % (c, wins[(xi, c)]/reps) for c in cps))

# (3) Exact expected one-step risk gap E D_m (noise-free) for over40 and over50: where does it turn positive?
cV = np.concatenate([[0], np.cumsum(V0)]); cT = np.concatenate([[0], np.cumsum(w.THETA**2)])
for name, a, mmax in (("over40", 0.4, 3_000_000), ("over50", 0.5, 150_000)):
    m = np.arange(burn, mmax+1); a_ = w.sizes(m, 1/3).astype(int); c_ = w.sizes(m, a).astype(int)
    ED = (cV[c_]-cV[a_])/m - (cT[c_]-cT[a_]); neg = m[ED <= 0]
    S = np.cumsum((m+1.0)*ED); negS = m[S <= 0]
    print("(3) noise-free %s: E D_m > 0 for all m > %s (range to %d); cumulative signal (xi=1) > 0 for all n > %s" % (name, neg.max() if len(neg) else burn, mmax, negS.max() if len(negS) else burn))

# (4) Noise-free simulation, opt vs over50
Jh = w.sizes(ms, 0.5).astype(int); Jmax = Jh.max(); mask_g = np.arange(Jmax)[None, :] < Jg[:, None]; mask_h = np.arange(Jmax)[None, :] < Jh[:, None]
rng = np.random.default_rng(12); wins = {(xi, c): 0 for xi in (0, 1, 2) for c in cps}; reps = 100
for r in range(reps):
    X = rng.random(n); B = w.basis(X); Y = w.matmul(B, w.THETA)
    P = B[:, :Jmax]; th = np.cumsum(Y[:, None] * P, 0)[ms-1] / ms[:, None]
    pred = th * P[ms]; eg = ((pred*mask_g).sum(1) - Y[ms])**2; eh = ((pred*mask_h).sum(1) - Y[ms])**2
    for xi in (0, 1, 2):
        d = np.cumsum((ms+1.0)**xi * (eh - eg))
        for c in cps: wins[(xi, c)] += d[c-burn-1] > 0
print("(4) noise-free P(wRV picks opt over over50), %d trajectories:" % reps)
for xi in (0, 1, 2): print("    xi=%d: " % xi + "  ".join("n=%d: %.3f" % (c, wins[(xi, c)]/reps) for c in cps))
