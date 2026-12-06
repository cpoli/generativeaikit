r"""
Optimal Brain Damage (1989)
===========================

LeCun, Denker and Solla ranked weights by the increase in loss their removal
would cause, from a second-order Taylor expansion with a *diagonal* Hessian:

.. math::

   \delta L \approx \tfrac12 \sum_q H_{qq}\, \delta w_q^2
   \quad\Longrightarrow\quad s_q = \tfrac12 H_{qq} w_q^2 .

For one linear layer with calibration inputs :math:`X` the loss
:math:`\|XW - X\hat W\|^2` has Hessian :math:`H = 2X^\top X` for every output,
so OBD keeps the weights whose input features carry the most energy, where
magnitude pruning looks at :math:`|w_q|` alone.

Prune every linear layer of the bundled Shakespeare TinyGPT and compare.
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
print(f"uncompressed perplexity {base:.2f}")

# %%
# Perplexity against sparsity
# ---------------------------
# Each layer keeps the same fraction of its weights; ``compress_model`` records
# a layer's inputs on the model compressed so far and replaces its weight.

sparsity = [0.1, 0.3, 0.5, 0.6, 0.7]
curves: dict[str, list[float]] = {"magnitude": [], "OBD": []}
for s in sparsity:
    for name, prune in [("magnitude", ef.magnitude_prune), ("OBD", ef.obd_prune)]:
        m = ef.compress_model(gpt, lambda W, X, f=prune, s=s: f(W, X, s), calib)
        assert abs(m.density - (1 - s)) < 0.01
        curves[name].append(ef.perplexity(m.model, val))
for s, a, b in zip(sparsity, *curves.values(), strict=True):
    print(f"sparsity {s:.1f}  magnitude {a:6.2f}  OBD {b:6.2f}")
assert curves["OBD"][2] < curves["magnitude"][2]

# %%
# An independent check
# --------------------
# With orthogonal input features :math:`X^\top X` is diagonal, the diagonal
# Hessian is exact, and the layer error must equal the sum of the saliencies of
# the pruned weights. Recompute them by hand.

X = np.diag([1.0, 2.0, 3.0, 0.5, 1.5, 0.2])
W = np.random.default_rng(0).normal(size=(6, 3))
res = ef.obd_prune(W, X, 0.5)
saliency = 0.5 * (2 * np.diag(X.T @ X))[:, None] * W**2
pruned = res.weight == 0
assert abs(res.error - saliency[pruned].sum()) < 1e-10
assert abs(res.error - ef.layer_error(W, res.weight, X)) < 1e-10

fig, ax = plt.subplots(figsize=(6, 4))
plots.plot_sweep(sparsity, curves, baseline=base, xlabel="sparsity", log=True, ax=ax)
ax.set_title("OBD against magnitude pruning, TinyGPT on Shakespeare")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# OBD as published zeroes weights and then *retrains*. Prune to 60% with
# ``ef.obd_prune``, then fine-tune for 200 steps with ``ef.train_lm`` and an
# ``ef.MaskedOptimizer`` -- how much of the perplexity comes back?
#
# A worked solution is in :doc:`/exercises/efficiency`.
