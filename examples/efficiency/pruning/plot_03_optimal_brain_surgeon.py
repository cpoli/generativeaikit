r"""
Optimal Brain Surgeon (1993)
============================

Hassibi and Stork kept the full inverse Hessian. Removing weight :math:`q`
under the constraint :math:`e_q^\top \delta w + w_q = 0` gives the saliency and
the update of every *other* weight in closed form:

.. math::

   L_q = \frac{w_q^2}{2\,[H^{-1}]_{qq}}, \qquad
   \delta w = -\frac{w_q}{[H^{-1}]_{qq}}\, H^{-1} e_q .

OBD only removes; OBS removes and compensates, then updates :math:`H^{-1}` by
the same rank-one formula before the next removal. For a linear layer each
removal is the exact least-squares optimum.

Compare the two, and magnitude pruning, on the bundled TinyGPT.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import efficiency as ef
from generativeaikit.efficiency.visualizers import plots

gpt = ef.load_gpt()
val = ef.corpus("val")
calib = ef.corpus("train")[: 64 * 32].reshape(64, 32)
base = ef.perplexity(gpt, val)

sparsity = [0.3, 0.5, 0.6, 0.7]
methods = {"magnitude": ef.magnitude_prune, "OBD": ef.obd_prune, "OBS": ef.obs_prune}
curves: dict[str, list[float]] = {name: [] for name in methods}
for s in sparsity:
    for name, prune in methods.items():
        m = ef.compress_model(gpt, lambda W, X, f=prune, s=s: f(W, X, s), calib)
        curves[name].append(ef.perplexity(m.model, val))
for i, s in enumerate(sparsity):
    print(f"sparsity {s:.1f}  " + "  ".join(f"{k} {v[i]:6.2f}" for k, v in curves.items()))
assert all(o < d for o, d in zip(curves["OBS"], curves["OBD"], strict=True))

# %%
# An independent check
# --------------------
# Remove one weight per output with OBS, then brute-force it: drop each input in
# turn, refit the remaining weights by least squares, and keep the best. The
# errors agree to rounding.

rng = np.random.default_rng(1)
X = rng.normal(size=(200, 6)) @ rng.normal(size=(6, 6))
W = rng.normal(size=(6, 3))
res = ef.obs_prune(W, X, 1 / 6, damp=0.0)
brute = 0.0
for j in range(3):
    best = np.inf
    for q in range(6):
        rest = [i for i in range(6) if i != q]
        coef = np.linalg.lstsq(X[:, rest], X @ W[:, j], rcond=None)[0]
        best = min(best, float(np.sum((X @ W[:, j] - X[:, rest] @ coef) ** 2)))
    brute += best
print(f"OBS error {res.error:.6f}, brute force {brute:.6f}")
assert abs(res.error - brute) < 1e-8 * brute

fig, ax = plt.subplots(figsize=(6, 4))
plots.plot_sweep(sparsity, curves, baseline=base, xlabel="sparsity", log=True, ax=ax)
ax.set_title("Compensating the surviving weights")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# OBS costs a :math:`d \times d` inverse per removal sequence. Time
# ``ef.obs_prune`` against ``ef.obd_prune`` on a random ``(128, 64)`` layer
# with 1000 calibration rows. Which part of the loop dominates?
#
# A worked solution is in :doc:`/exercises/efficiency`.
