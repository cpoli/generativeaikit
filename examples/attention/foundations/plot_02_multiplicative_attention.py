r"""
Multiplicative attention (Luong et al., 2015)
=============================================

Luong, Pham and Manning simplified Bahdanau's scorer. The decoder first updates its
state :math:`h_t`, then scores the encoder states :math:`\bar h_s` by a product:

.. math::

   \mathrm{score}(h_t, \bar h_s) =
   \begin{cases}
     h_t^\top \bar h_s & \text{dot} \\
     h_t^\top W_a \bar h_s & \text{general} \\
     (W_a h_t)_s & \text{location}
   \end{cases}
   \qquad
   \tilde h_t = \tanh\left(W_c [c_t; h_t]\right).

*Dot* has no parameters at all, and is the score the transformer kept. *Location*
ignores the keys and predicts the alignment from the decoder state alone, which works
on reversal because the alignment depends only on the step. All three are trained on
the reversal task of the previous example.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit.attention import Seq2SeqAttention
from generativeaikit.attention.visualizers import plot_attention, plot_bars

L, V = 10, 8


def reverse_task(n, seed):
    t = datasets.sequence_task("reverse", n, L, V, seed).tokens
    return t[:, :L], t[:, L + 1 :]


def fit(score, steps=600):
    model = Seq2SeqAttention(V, 32, rng=0, score=score, max_len=L)
    opt = nn.Adam(model.parameters(), lr=1e-2)
    batches = lambda rng: reverse_task(32, int(rng.integers(1 << 30)))  # noqa: E731
    nn.train(model, batches, lambda m, b: m.loss(*b), opt, steps, 0, 10**9, clip=1.0)
    return model


src, tgt = reverse_task(256, seed=123)
models = {s: fit(s) for s in ("dot", "general", "location")}
acc = {s: float((m.translate(src, L) == tgt).mean()) for s, m in models.items()}

# %%
# Accuracy
# --------
# Greedy decoding of 256 unseen sequences; chance is 1/8.
print({k: round(v, 3) for k, v in acc.items()})
assert min(acc.values()) > 0.9

# %%
# Alignments
# ----------
# Every score finds the reversal. The weights land on the symbol being written,
# :math:`L - 1 - t`, or (``general`` here) one place to its right, whose GRU state has
# just read it as well; together the two hold most of the weight.
align = {s: m.alignments(src, tgt).mean(0) for s, m in models.items()}
t = np.arange(L)
for s, a in align.items():
    near = a[t, L - 1 - t] + a[t, np.minimum(L - t, L - 1)] * (t > 0)
    print(f"{s:8s} argmax {a.argmax(1).tolist()}  mass near target {near.mean():.2f}")
    assert np.all(np.isin(a.argmax(1) - (L - 1 - t), [0, 1]))
    assert near.mean() > 0.6

fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
plot_bars(acc, axes[0], ylabel="accuracy", reference=1 / V, title="reversal, length 10")
for ax, (s, a) in zip(axes[1:], align.items(), strict=True):
    plot_attention(a, ax, title=s)
    ax.set_xlabel("source $s$")
axes[1].set_ylabel("output step $t$")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Location attention cannot handle a source longer than ``max_len``. Why can dot
# attention? See :doc:`/exercises/attention`.
