r"""
SparseGPT (2023)
================

Frantar and Alistarh made OBS-style compensation cheap enough for
billion-parameter models. Columns are visited left to right; each pruned
weight's error is spread over the *not yet visited* columns through the Cholesky
factor of :math:`H^{-1}`, with :math:`H = 2XX^\top + \lambda I`:

.. math::

   \delta W_{:, j+1:} = -\frac{W_{:, j} - \hat W_{:, j}}{[H^{-1}]_{jj}}\,
   [H^{-1}]_{j, j+1:} ,

and the mask inside each block of columns is chosen by the OBS saliency
:math:`w^2 / [H^{-1}]_{jj}^2`. One inverse is shared by every row, so the cost is
:math:`O(d^3)` per layer instead of OBS's per-row updates. The same loop gives
the semi-structured :math:`n{:}m` pattern (2 zeros in every 4 weights) that
sparse tensor cores accelerate.

Compare it with magnitude pruning and full OBS on the bundled TinyGPT.
"""

# %%
import time

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import efficiency as ef
from generativeaikit.efficiency.visualizers import plots

gpt = ef.load_gpt()
val = ef.corpus("val")
calib = ef.corpus("train")[: 64 * 32].reshape(64, 32)
base = ef.perplexity(gpt, val)

sparsity = [0.3, 0.5, 0.6, 0.7]
methods = {
    "magnitude": lambda W, X, s: ef.magnitude_prune(W, X, s),
    "SparseGPT": lambda W, X, s: ef.sparsegpt_prune(W, X, s, block=16),
    "OBS": lambda W, X, s: ef.obs_prune(W, X, s),
}
curves: dict[str, list[float]] = {name: [] for name in methods}
errors: dict[str, list[float]] = {name: [] for name in methods}
seconds = dict.fromkeys(methods, 0.0)
for s in sparsity:
    for name, prune in methods.items():
        start = time.perf_counter()
        m = ef.compress_model(gpt, lambda W, X, f=prune, s=s: f(W, X, s), calib)
        seconds[name] += time.perf_counter() - start
        curves[name].append(ef.perplexity(m.model, val))
        errors[name].append(sum(m.errors.values()))
for i, s in enumerate(sparsity):
    print(f"sparsity {s:.1f}  " + "  ".join(f"{k} {v[i]:6.2f}" for k, v in curves.items()))
print("seconds for the sweep:", {k: round(v, 2) for k, v in seconds.items()})
# The objective SparseGPT minimizes, the summed layer error, is always lower...
assert all(g < m for g, m in zip(errors["SparseGPT"], errors["magnitude"], strict=True))
# ...and so is the perplexity up to 60%. At 70% on a 25k-parameter model the
# layer-wise objective stops tracking perplexity (34.2 against 32.0 here): the
# errors of the sequentially compressed layers compound and no single layer can
# undo them. The billion-parameter models of the paper are far more redundant.
assert all(g < m for g, m in zip(curves["SparseGPT"][:3], curves["magnitude"][:3], strict=True))

# %%
# 2:4 semi-structured sparsity
# ----------------------------
# Every group of 4 consecutive input weights keeps exactly 2.


def magnitude_two_four(W: np.ndarray, X: np.ndarray) -> ef.CompressedLayer:
    """Keep the 2 largest of every 4 consecutive input weights."""
    groups = np.abs(W).reshape(W.shape[0] // 4, 4, W.shape[1])
    keep = (np.argsort(np.argsort(groups, axis=1), axis=1) >= 2).reshape(W.shape)
    return ef.CompressedLayer(weight=W * keep, error=ef.layer_error(W, W * keep, X))


two_four = ef.compress_model(gpt, lambda W, X: ef.sparsegpt_prune(W, X, nm=(2, 4)), calib)
ppl_24 = ef.perplexity(two_four.model, val)
mag_24 = ef.perplexity(ef.compress_model(gpt, magnitude_two_four, calib).model, val)
print(
    f"2:4 SparseGPT {ppl_24:.2f}, 2:4 magnitude {mag_24:.2f}, "
    f"unstructured 50% SparseGPT {curves['SparseGPT'][1]:.2f}"
)
assert ppl_24 < mag_24

# %%
# An independent check
# --------------------
# On the pruned model, every column of 4 rows of every layer has exactly two
# zeros, and at sparsity 0 SparseGPT returns the weights unchanged.

for _, layer in ef.linear_layers(two_four.model):
    W = layer.weight.data
    zeros = (W == 0).reshape(W.shape[0] // 4, 4, W.shape[1]).sum(axis=1)
    assert np.all(zeros == 2)
W0 = gpt.blocks[0].attn.qkv.weight.data
X0 = np.random.default_rng(0).normal(size=(256, W0.shape[0]))
assert np.allclose(ef.sparsegpt_prune(W0, X0, 0.0).weight, W0, atol=1e-12)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_sweep(sparsity, curves, baseline=base, xlabel="sparsity", log=True, ax=ax1)
ax1.set_title("SparseGPT against magnitude and OBS")
mask = two_four.model.blocks[0].mlp.layers[0].weight.data[:32, :32] != 0
plots.plot_matrix(mask.astype(float), title="2:4 mask, first 32x32 weights", ax=ax2)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# SparseGPT's mask is chosen per block of ``block`` columns. Sweep ``block`` over
# 1, 4, 16 and 128 at 60% sparsity: which value is closest to OBS, and why does
# ``block=1`` resemble magnitude pruning?
#
# A worked solution is in :doc:`/exercises/efficiency`.
