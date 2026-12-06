r"""
The Gumbel-max trick (1954)
===========================

Emil Gumbel's extreme-value distribution has a remarkable property: adding
independent standard Gumbel noise :math:`G_i = -\log(-\log U_i)` to logits
:math:`\ell_i` and taking the arg max draws from the softmax,

.. math::

   P\Big(\arg\max_i (\ell_i + G_i) = j\Big) = \frac{e^{\ell_j}}{\sum_i e^{\ell_i}}.

No normalising constant is ever computed. Keeping the top :math:`k` instead of
the arg max samples :math:`k` tokens without replacement (Kool, van Hoof and
Welling, 2019), the trick behind stochastic beam search.

Check both claims with a chi-square test.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.decoding.utils import softmax
from generativeaikit.decoding.visualizers import plots

dec = generativeaikit.decoding
logits = np.array([2.0, 1.0, 0.5, 0.0, -1.0, -3.0])
probs = softmax(logits)

# %%
# Gumbel-max against the softmax
# ------------------------------
# Twenty thousand arg maxes of noisy logits, compared with the exact softmax.

rng = np.random.default_rng(0)
draws = np.array([dec.gumbel_max(logits, rng) for _ in range(20_000)])
test = dec.chi_square_test(draws, probs)
print(f"chi-square {test.statistic:.2f} on {test.dof} dof, p = {test.p_value:.3f}")
assert test.p_value > 0.01

# %%
# Top-k without replacement
# -------------------------
# The first draw of ``gumbel_top_k`` is again softmax distributed. The second,
# given the first, follows the softmax with the first token removed.

pairs = np.array([dec.gumbel_top_k(logits, 2, rng) for _ in range(20_000)])
assert np.all(pairs[:, 0] != pairs[:, 1])
second = pairs[pairs[:, 0] == 0, 1]
cond = probs.copy()
cond[0] = 0
cond /= cond.sum()
test2 = dec.chi_square_test(second, cond)
print(f"second token given the first is 0: p = {test2.p_value:.3f}")
assert test2.p_value > 0.01

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_categorical(probs, draws, ax=axes[0])
axes[0].set_title("Gumbel-max samples")
plots.plot_categorical(cond, second, ax=axes[1])
axes[1].set_title("Second Gumbel-top-2 token, first = 0")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that the maximum :math:`\max_i (\ell_i + G_i)` is itself Gumbel with
# location :math:`\log \sum_i e^{\ell_i}`: estimate its mean from the samples
# and compare it with ``logsumexp(logits) + 0.5772``.
#
# A worked solution is in :doc:`/exercises/decoding`.
