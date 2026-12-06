r"""
RETRO: chunked cross-attention over neighbours (2021)
=====================================================

Borgeaud et al. split the input into chunks of :math:`m` tokens, retrieved neighbours
(chunk plus continuation) for each, and let the decoder cross-attend to the neighbours
of the previous chunk only, which keeps it causal:

.. math::

   \mathrm{CCA}(H_u, E_{u-1}) = \mathrm{softmax}\!\left(\frac{H_u W_Q (E_{u-1} W_K)^\top}
   {\sqrt d}\right) E_{u-1} W_V .

The paper's own caution is leakage: much of the gain comes from neighbours that overlap
the evaluation text. A tiny RETRO shows exactly that.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tools.utils import shakespeare_ids
from generativeaikit.tools.visualizers import plots

tl = generativeaikit.tools
neural = generativeaikit.neural

# %%
# Neighbours for every chunk
# --------------------------
# Context 64, chunks of 16, two neighbours of 32 characters each. During training the
# neighbours come from an index that contains the training text itself.

C, T = 16, 64
tok, train_ids, val_ids = shakespeare_ids()
V = tok.vocab_size


def with_neighbours(index, ids, n):
    w = tl.windows(ids, T + 1, T, n)
    nb, _ = tl.retrieve_chunks(index, w[:, :T].reshape(-1, C), k=2)
    return w, index.neighbours(nb).reshape(len(w), T // C, 2, 2 * C)


train_index = tl.build_chunk_index(train_ids[:200_000], C)
val = val_ids[:4816]
leak_index = tl.build_chunk_index(val, C)
tw, tn = with_neighbours(train_index, train_ids[:200_000], 3000)
vw, vn = with_neighbours(train_index, val, 75)
_, vleak = with_neighbours(leak_index, val, 75)

model = tl.RETRO(V, 32, 2, 4, T, C, seed=0)
print(model.num_parameters(), "parameters")


def loss(m, b):
    return neural.cross_entropy(m(tw[b, :T], tn[b]), tw[b, 1:])


neural.train(
    model,
    lambda rng: rng.integers(len(tw), size=16),
    loss,
    neural.AdamW(model.parameters(), lr=3e-3),
    steps=600,
    seed=0,
    log_every=600,
    schedule=lambda s: neural.cosine(s, 3e-3, 600, warmup=50),
)
model.eval()

# %%
# Where the gain comes from
# -------------------------
# Validation perplexity with no neighbours, with neighbours from the training text, and
# with neighbours from an index that contains the validation text. Trained on neighbours
# that held its own text, the model learned to copy; honest neighbours mislead it, and
# only overlapping ones pay off.

ppl = {}
with neural.no_grad():
    for name, nb in (("no neighbours", None), ("train index", vn), ("leaked index", vleak)):
        ppl[name] = float(np.exp(neural.cross_entropy(model(vw[:, :T], nb), vw[:, 1:]).item()))
for k, v in ppl.items():
    print(f"{k:14s} perplexity {v:.2f}")
assert ppl["leaked index"] < ppl["train index"] - 1.0
assert ppl["leaked index"] < ppl["no neighbours"] - 1.0

fig, ax = plt.subplots(figsize=(7, 4))
plots.plot_rates(ppl, ylabel="validation perplexity", ax=ax)
ax.set_ylim(0, max(ppl.values()) * 1.15)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Count the 8-gram overlap between each validation chunk and its first train-index
# neighbour, and bin the per-chunk perplexity gain by that overlap, as the paper does.
#
# A worked solution is in :doc:`/exercises/tools`.
