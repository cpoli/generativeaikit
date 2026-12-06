r"""
RAG: retrieval-augmented generation (2020)
==========================================

Lewis et al. retrieved :math:`K` passages :math:`z` for an input :math:`x` and let a
generator condition on each one, marginalising the retriever out either once per
sequence or at every token,

.. math::

   p_{seq}(y \mid x) = \sum_z p(z \mid x) \prod_i p(y_i \mid x, z, y_{<i}), \qquad
   p_{tok}(y \mid x) = \prod_i \sum_z p(z \mid x)\, p(y_i \mid x, z, y_{<i}).

Knowledge lives in the index, so updating it changes what the model knows without
retraining. Here the generator is a TinyGPT that reads a retrieved 32-character chunk,
then the 16-character prompt, and predicts the next 16 characters.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tools.utils import shakespeare_ids
from generativeaikit.tools.visualizers import plots

tl = generativeaikit.tools

# %%
# Training the generator to read
# ------------------------------
# Half the training examples see the chunk that holds their own continuation, half
# their best other match, so the generator learns to copy only when copying helps.

C = 16
tok, train_ids, val_ids = shakespeare_ids()
V, text = tok.vocab_size, train_ids[:200_000]
index = tl.build_chunk_index(text, C)
w = tl.windows(text, 2 * C, 2 * C, 4000)
x, t = w[:, :C], w[:, C:]
own = np.arange(len(w)) * 2
other, _ = tl.retrieve_chunks(index, x, k=1, exclude=own)
rng = np.random.default_rng(0)
z = np.where(rng.random(len(w)) < 0.5, own, other[:, 0])
generator = tl.train_masked_lm(*tl.rag_inputs(index.neighbours(z), x, t), V, 800, seed=0)
print(f"{generator.num_parameters()} parameters, {len(index)} chunks in the index")

# %%
# Swapping the index
# ------------------
# The same generator on validation prompts, retrieving from the training text only, or
# from an index that also holds the validation play. No weight changes.

val = val_ids[: 301 * 2 * C]
vw = tl.windows(val, 2 * C, 2 * C, 300)
vx, vt = vw[:, :C], vw[:, C:]
updated = tl.build_chunk_index(np.concatenate([text, val]), C)
uniform = np.full((len(vx), 4), -np.log(4))
ppl = {}
for name, ix in (("train index", index), ("train + val index", updated)):
    nb, scores = tl.retrieve_chunks(ix, vx, k=4)
    lp = np.stack(
        [
            tl.target_logprobs(generator, *tl.rag_inputs(ix.neighbours(nb[:, j]), vx, vt))
            for j in range(4)
        ],
        axis=1,
    )
    prior = scores / 0.05
    prior -= np.logaddexp.reduce(prior, axis=1, keepdims=True)
    ppl[f"{name}\ntop-1"] = float(np.exp(-lp[:, 0].mean()))
    for mode in ("sequence", "token"):
        ppl[f"{name}\nRAG-{mode}"] = float(np.exp(-tl.rag_marginal(lp, prior, mode).mean() / C))
for k, v in ppl.items():
    print(k.replace("\n", ", "), f"perplexity {v:.2f}")
assert ppl["train + val index\nRAG-token"] < ppl["train index\nRAG-token"] - 1.0
assert ppl["train index\nRAG-token"] < ppl["train index\ntop-1"]  # marginalising helps

fig, ax = plt.subplots(figsize=(9, 4))
plots.plot_rates(ppl, ylabel="validation perplexity", ax=ax)
ax.set_ylim(0, max(ppl.values()) * 1.15)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Prove that with a single retrieved passage RAG-sequence and RAG-token agree, and that
# with identical passages they agree for any :math:`K`.
#
# A worked solution is in :doc:`/exercises/tools`.
