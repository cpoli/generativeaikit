r"""
Rank collapse: attention is not all you need (Dong, Cordonnier and Loukas, 2021)
================================================================================

A softmax attention layer replaces each token by a weighted average of all tokens. Repeat
it and the tokens become the same vector. Dong et al. proved that a network of attention
layers alone converges to a rank-one matrix *doubly exponentially* in the depth
:math:`L`,

.. math::

   \min_{v} \lVert X^{(L)} - \mathbf 1 v^\top \rVert
   \;\lesssim\; \varepsilon^{\,3^{L}} , \qquad \varepsilon < 1 ,

because the more alike the tokens are, the more uniform the next attention map is. Skip
connections and MLPs stop the collapse, the paper shows, which explains what the
plain-looking parts of the block are for.

Here 32 random tokens pass through random attention layers, with and without the skip.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.attention import rank_collapse

# %%
# Distance from rank one
# ----------------------
# The distance is 1 when the tokens average to zero and 0 when they are all equal.
# Medians over ten random networks.
DEPTH = 6
pure = np.median([rank_collapse(DEPTH, seed=s) for s in range(10)], axis=0)
skip = np.median([rank_collapse(DEPTH, skip=True, seed=s) for s in range(10)], axis=0)
print("attention only:", " ".join(f"{v:.1e}" for v in pure))
print("with skip:     ", " ".join(f"{v:.2f}" for v in skip))
assert pure[5] < 1e-6
assert skip[5] > 0.3

# %%
# Doubly exponential: the exponent triples
# ----------------------------------------
# If the distance is :math:`\varepsilon^{3^L}`, its logarithm triples at each layer. That is
# what the last layers do before rounding stops the curve near :math:`10^{-15}`.
log = np.log10(pure)
ratio = log[3:5] / log[2:4]
print("growth of the logarithm per layer:", np.round(ratio, 2))
assert (ratio > 2.5).all()

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
layers = np.arange(DEPTH + 1)
axes[0].semilogy(layers, pure, "o-", label="attention only")
axes[0].semilogy(layers, skip, "s-", label="attention + skip")
axes[0].set_xlabel("layer")
axes[0].set_ylabel("distance from rank one")
axes[0].legend(frameon=False, loc="lower left")
axes[0].set_title("32 tokens through random layers")
axes[1].plot(layers[1:5], -log[1:5], "o-", label="attention only")
axes[1].set_yscale("log", base=2)
axes[1].set_xlabel("layer")
axes[1].set_ylabel(r"$-\log_{10}$ distance")
axes[1].set_title("a straight line here is doubly exponential")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Why does a token average :math:`\mathbf 1 v^\top` stay of rank one in every later
# attention layer? See :doc:`/exercises/attention`.
