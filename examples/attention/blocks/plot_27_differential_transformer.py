r"""
Differential Transformer: subtracting two attention maps (Ye et al., 2024)
==========================================================================

Softmax never gives a weight of exactly zero, so irrelevant tokens always receive a
little attention, and over a long context the little adds up. The Differential
Transformer computes two maps and subtracts them, as a differential amplifier cancels the
noise common to its two inputs:

.. math::

   \operatorname{DiffAttn}(X) = \Bigl(\operatorname{softmax}\frac{Q_1K_1^\top}{\sqrt d}
   - \lambda \operatorname{softmax}\frac{Q_2K_2^\top}{\sqrt d}\Bigr) V ,

with a learned :math:`\lambda` that starts between 0.2 in the first layer and 0.8 in the
deep ones. The paper reports better retrieval
from long contexts and fewer hallucinations at equal size.

The subtraction helps only as far as the two maps share their background. This example
measures that condition directly on constructed scores.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.attention import DifferentialAttention

# %%
# Common background, one relevant token
# -------------------------------------
# 64 tokens with random scores, token 0 raised by 3 in the first map only. Each map adds
# its own noise of standard deviation :math:`\sigma` to the shared background. The
# quality is the share of the total absolute weight that lands on token 0.
rng = np.random.default_rng(0)
shared = rng.normal(size=(2000, 64))


def softmax(scores):
    e = np.exp(scores - scores.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def maps(own):
    first = shared + own * rng.normal(size=shared.shape)
    first[:, 0] += 3.0
    return softmax(first), softmax(shared + own * rng.normal(size=shared.shape))


def share(weights):
    return float((np.abs(weights[:, 0]) / np.abs(weights).sum(-1)).mean())


mixes = np.linspace(0, 1, 21)
curves = {}
for own in (0.0, 0.3, 1.0):
    one, two = maps(own)
    curves[own] = np.array([share(one - lam * two) for lam in mixes])
    print(f"own noise {own}: share {curves[own][0]:.2f} alone, {curves[own][16]:.2f} at 0.8")
    if own == 0.3:
        example = one[0], (one - 0.8 * two)[0]
assert curves[0.3][16] > 1.5 * curves[0.3][0]
assert curves[1.0][16] < curves[1.0][0]

# %%
# With a mostly shared background the subtraction nearly doubles the share of the relevant
# token. When each map has independent noise as strong as the shared part, there is
# nothing to cancel and the second map only adds error.
fig, axes = plt.subplots(1, 2, figsize=(11, 4), width_ratios=(1.4, 1))
axes[0].bar(np.arange(64) - 0.2, example[0], 0.4, label="one map")
axes[0].bar(np.arange(64) + 0.2, example[1], 0.4, label="difference, mix 0.8")
axes[0].axhline(0, color="0.3", lw=0.8)
axes[0].set_xlabel("token (the relevant one is 0)")
axes[0].set_ylabel("weight")
axes[0].legend(frameon=False)
axes[0].set_title("one draw, own noise 0.3")
for own, curve in curves.items():
    axes[1].plot(mixes, curve, label=f"own noise {own}")
axes[1].axvline(0.8, color="0.6", ls="--", lw=1)
axes[1].set_xlabel(r"mix $\lambda$")
axes[1].set_ylabel("share of weight on the relevant token")
axes[1].legend(frameon=False, loc="upper left")
axes[1].set_title("what the subtraction buys")
fig.tight_layout()
plt.show()

# %%
# The layer
# ---------
# :class:`~generativeaikit.attention.DifferentialAttention` learns both maps and the mix.
# Its rows sum to :math:`1 - \lambda`, not to 1, and may hold negative weights. On the
# kit's small recall tasks it matches standard attention and does not beat it: a context
# of a few dozen tokens leaves little noise to remove.
layer = DifferentialAttention(32, 4, rng=0)
lam = float(layer.mix().data)
weights = layer.probs(nn.Tensor(rng.normal(size=(1, 16, 32))))
print(f"mix at the start {lam:.3f}, row sums {weights.sum(-1).min():.3f}")
assert np.allclose(weights.sum(-1), 1 - lam, rtol=1e-6)
assert weights.min() < 0

# %%
# Exercise
# --------
# For which :math:`\lambda` do the weights of two identical maps vanish, and what does the
# layer then output? See :doc:`/exercises/attention`.
