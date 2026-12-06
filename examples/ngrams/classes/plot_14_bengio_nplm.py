r"""
Bengio's neural probabilistic language model (2003)
===================================================

Yoshua Bengio, Réjean Ducharme, Pascal Vincent and Christian Jauvin learned
a vector :math:`C(w)` for every word together with a network that predicts
the next word from the vectors of the previous ones:

.. math::

   y = b + W x + U \tanh(d + H x), \qquad
   P(w_t \mid w_{t-n+1}^{t-1}) = \operatorname{softmax}(y)_{w_t},

with :math:`x` the concatenated context vectors. Similar words get similar
vectors, so the model generalizes to n-grams it never saw, the escape from
the curse of dimensionality that smoothing could only patch. Their best
result mixed the network with an interpolated trigram.

Train a trigram NPLM with hand-written backpropagation on Shakespeare's
1000 most frequent words.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.ngrams.utils import text
from generativeaikit.ngrams.visualizers import plots

ng = generativeaikit.ngrams
words = text.words(generativeaikit.datasets.shakespeare("train"))
vocab = text.build_vocabulary(words, max_size=1000)
train = vocab.encode(words)
val = vocab.encode(text.words(generativeaikit.datasets.shakespeare("val")))
V = len(vocab)

# %%
# Gradients by hand
# -----------------
# ``nplm_gradients`` backpropagates through the softmax, the tanh layer and
# the embedding lookup. Compare it with central differences on a few
# parameters.

small = ng.init_nplm(V, 3, embedding_dim=4, hidden=5, seed=1)
ctx, tgt = ng.windows(train[:40], 3)[:, :2], ng.windows(train[:40], 3)[:, 2]
_, grads = ng.nplm_gradients(small, ctx, tgt)
eps = 1e-6
for name, (i, j) in [("C", (ctx[0, 0], 1)), ("H", (2, 3)), ("U", (tgt[0], 4)), ("W", (tgt[1], 0))]:
    up, down = (getattr(small, name).copy() for _ in range(2))
    up[i, j] += eps
    down[i, j] -= eps
    lu = ng.nplm_loss(ng.NPLM(**{**small.__dict__, name: up}), ctx, tgt)
    ld = ng.nplm_loss(ng.NPLM(**{**small.__dict__, name: down}), ctx, tgt)
    numeric, analytic = (lu - ld) / (2 * eps), getattr(grads, name)[i, j]
    print(f"dL/d{name}[{i},{j}]: analytic {analytic:+.6e}, numeric {numeric:+.6e}")
    assert abs(numeric - analytic) < 1e-7

# %%
# Training
# --------
# Sixteen-dimensional vectors, 32 tanh units and direct connections: about
# 82,000 parameters, trained by SGD for 2000 steps.

model = ng.init_nplm(V, 3, embedding_dim=16, hidden=32, seed=2003)
print(f"{model.n_params} parameters")
run = ng.train_nplm(train, model, steps=2000, batch_size=128, lr=2.0, seed=2003)
assert model.n_params < 100_000 and run.losses[-100:].mean() < run.losses[:100].mean() - 1

# %%
# Against Kneser-Ney, and the mixture
# -----------------------------------
# On so little data the network alone trails a Kneser-Ney trigram, but the
# two make different errors: a 50/50 mixture of their probabilities beats
# both, as in Bengio et al.'s Table 1.

kn = ng.kneser_ney(train, V, 3)
p_nn = np.exp(ng.log_probs(run.model, val))
p_kn = np.exp(ng.log_probs(kn, val))
pp = {
    "NPLM": float(np.exp(-np.mean(np.log(p_nn)))),
    "modified KN": float(np.exp(-np.mean(np.log(p_kn)))),
    "mixture": float(np.exp(-np.mean(np.log((p_nn + p_kn) / 2)))),
}
for name, p in pp.items():
    print(f"{name:>12}: {p:.1f}")
assert pp["mixture"] < min(pp["NPLM"], pp["modified KN"])

# Nearest neighbours in the learned embedding space.
C = run.model.C / np.linalg.norm(run.model.C, axis=1, keepdims=True)
for w in ["king", "thou", "love"]:
    sims = C @ C[vocab.encode([w])[0]]
    print(f"{w:>5}:", vocab.decode(np.argsort(-sims)[1:7].tolist()))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
smooth = np.convolve(run.losses, np.ones(50) / 50, mode="valid")
plots.plot_curve(smooth, ax=axes[0], label="training loss (50-step mean)", ylabel="nats")
axes[0].set_title("SGD on the NPLM")
plots.plot_perplexities(list(pp), list(pp.values()), ax=axes[1], highlight="mixture")
axes[1].set_xlabel("validation perplexity (1000-word vocabulary)")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Bengio et al. found the direct connections ``W`` helped little on large
# data but sped up training. Train the same model with ``direct=False`` and
# compare its validation perplexity and parameter count.
#
# A worked solution is in :doc:`/exercises/ngrams`.
