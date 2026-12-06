r"""
kNN-LM: nearest neighbours for the next token (2020)
====================================================

Khandelwal et al. kept a trained language model frozen and stored, for every position
of a text, the pair (hidden state, next token). At test time the hidden state looks up
its :math:`k` nearest keys, and their next tokens form a second distribution,

.. math::

   p_{kNN}(y \mid x) \propto \sum_{(k_i, v_i) \in \mathcal{N}(x)} [v_i = y]
   \exp(-\lVert h(x) - k_i \rVert^2 / T), \qquad
   p = (1 - \lambda)\, p_{LM} + \lambda\, p_{kNN}.

Nothing is retrained: memorising more text means adding rows to the store.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tools.utils import shakespeare_ids, train_char_gpt
from generativeaikit.tools.visualizers import plots

tl = generativeaikit.tools

# %%
# A frozen model and its datastore
# --------------------------------
# A 30k-parameter character model, trained for 600 steps, writes one key per training
# position. Validation contexts query the store and the two distributions are mixed.

tok, train_ids, val_ids = shakespeare_ids()
V = tok.vocab_size
model = train_char_gpt(train_ids, V, 600, context=64, seed=0)
store = tl.build_datastore(model, train_ids, 64, max_windows=1000)
h, p_lm, y = tl.next_token_states(model, val_ids, 64, max_windows=100)
p_knn = tl.knn_probs(store, h, V, k=32, temperature=3.0, chunk=256)
curve = tl.interpolation_curve(p_lm, p_knn, y, np.linspace(0, 1, 11))
lam, best = curve.best
print(f"{len(store)} keys; LM alone {curve.perplexity[0]:.2f}, best {best:.2f} at lam={lam}")
assert best < curve.perplexity[0] - 0.1
assert curve.perplexity[-1] > curve.perplexity[0]  # the store alone is worse than the LM
assert 0 < lam < 1

# %%
# More memory, lower perplexity
# -----------------------------
# The same model with a smaller store: the gain grows with what the store holds.

sizes = (250, 500, 1000)
gains = []
for n in sizes:
    s = tl.build_datastore(model, train_ids, 64, max_windows=n)
    pk = tl.knn_probs(s, h, V, k=32, temperature=3.0, chunk=256)
    c = tl.interpolation_curve(p_lm, pk, y, np.linspace(0, 1, 11))
    gains.append(c.perplexity[0] - c.best[1])
print("perplexity gain by store size:", dict(zip(sizes, np.round(gains, 3), strict=False)))
assert gains[0] < gains[-1]

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_interpolation(curve, label="kNN-LM", ax=axes[0])
axes[1].plot([64 * n for n in sizes], gains, marker="o")
axes[1].set_xscale("log")
axes[1].set_xlabel("keys in the datastore")
axes[1].set_ylabel("perplexity gain")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that with ``k=1`` and the validation text itself in the store, the best mixture
# reaches perplexity 1 at :math:`\lambda = 1`. Why do causal keys make this exact?
#
# A worked solution is in :doc:`/exercises/tools`.
