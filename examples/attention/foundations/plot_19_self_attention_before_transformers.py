r"""
Self-attention before the transformer (Cheng et al., 2016; Parikh et al., 2016; Lin et al., 2017)
=================================================================================================

Before the transformer, three papers let a sentence attend to itself or dispensed with
the RNN between two sentences. Cheng et al. called it *intra-attention* and added it to
an LSTM. Parikh et al. compared two sentences by attention alone, with no recurrence,

.. math::

   e_{ij} = F(a_i)^\top F(b_j), \qquad
   \beta_i = \sum_j \operatorname{softmax}_j(e_{ij})\, b_j, \qquad
   \alpha_j = \sum_i \operatorname{softmax}_i(e_{ij})\, a_i ,

and Lin et al. summarized a sentence by several attention *hops*, kept apart by a
penalty:

.. math::

   A = \operatorname{softmax}\bigl(W_2 \tanh(W_1 H^\top)\bigr), \qquad M = AH, \qquad
   P = \lVert AA^\top - I \rVert_F^2 .

Here decomposable attention decides whether every word of one sentence occurs in
another, and the penalty stops three hops from reading the same words.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.attention import (
    DecomposableAttention,
    StructuredSelfAttention,
    redundancy_penalty,
)
from generativeaikit.attention.visualizers import plot_attention

# %%
# Attend, compare, aggregate
# --------------------------
# The pair is an entailment when all three words of :math:`b` occur in :math:`a`;
# otherwise one of them is a stranger. Word order does not matter, so nothing is lost
# without an RNN.
VOCAB = 20


def pairs(rng, n):
    a = np.stack([rng.permutation(VOCAB)[:6] for _ in range(n)])
    label = rng.integers(0, 2, n)
    b = np.stack([rng.permutation(row)[:3] for row in a])
    for i in np.flatnonzero(label == 0):
        b[i, rng.integers(3)] = rng.choice(np.setdiff1d(np.arange(VOCAB), a[i]))
    return a, b, label


def pair_batches(rng):
    while True:
        yield pairs(rng, 64)


net = DecomposableAttention(VOCAB, 16, 2, rng=0)
nn.train(
    net,
    pair_batches(np.random.default_rng(0)),
    lambda m, batch: nn.cross_entropy(m(batch[0], batch[1]), batch[2]),
    nn.Adam(net.parameters(), lr=3e-3),
    steps=400,
    seed=0,
    log_every=10**9,
)
a, b, label = pairs(np.random.default_rng(1), 1000)
with nn.no_grad():
    accuracy = float((net(a, b).data.argmax(-1) == label).mean())
    scores = net.scores(a[label == 1][:1], b[label == 1][:1])
scores = np.asarray(getattr(scores, "data", scores))[0].T
soft = np.exp(scores - scores.max(-1, keepdims=True))
soft /= soft.sum(-1, keepdims=True)
parameters = sum(p.data.size for p in net.parameters())
print(f"decomposable attention: accuracy {accuracy:.3f} with {parameters} parameters")
assert accuracy > 0.98

# %%
# Several hops over one sentence
# ------------------------------
# A 12-word sentence hides three topic words among fillers, one per topic, and the model
# must name all three from the :math:`3 \times 16` matrix :math:`M`.
TOPICS, VALUES, FILLERS, WORDS = 3, 4, 20, 12


def sentences(rng, n):
    x = rng.integers(TOPICS * VALUES, TOPICS * VALUES + FILLERS, (n, WORDS))
    y = rng.integers(0, VALUES, (n, TOPICS))
    for i in range(n):
        x[i, rng.permutation(WORDS)[:TOPICS]] = np.arange(TOPICS) * VALUES + y[i]
    return x, y


def sentence_batches(rng):
    while True:
        yield sentences(rng, 64)


class Reader(nn.Module):
    """Embedding, three attention hops and a linear read-out of the topics."""

    def __init__(self):
        super().__init__()
        gen = np.random.default_rng(0)
        self.embed = nn.Embedding(TOPICS * VALUES + FILLERS, 16, rng=gen, std=0.25)
        self.pool = StructuredSelfAttention(16, 16, 3, rng=gen)
        self.out = nn.Linear(3 * 16, TOPICS * VALUES, rng=gen)

    def forward(self, x):
        m, weights = self.pool(self.embed(x))
        return self.out(m.reshape(len(x), -1)).reshape(len(x), TOPICS, VALUES), weights


x, y = sentences(np.random.default_rng(1), 1000)
maps, penalties = {}, {}
for coefficient in (0.0, 0.1):
    reader = Reader()

    def loss(model, batch, c=coefficient):
        logits, weights = model(batch[0])
        fit = nn.cross_entropy(logits.reshape(-1, VALUES), batch[1].reshape(-1))
        return fit + c * redundancy_penalty(weights)

    nn.train(
        reader,
        sentence_batches(np.random.default_rng(0)),
        loss,
        nn.Adam(reader.parameters(), lr=5e-3),
        steps=600,
        seed=0,
        log_every=10**9,
    )
    with nn.no_grad():
        logits, weights = reader(x)
        penalties[coefficient] = redundancy_penalty(weights).item()
    maps[coefficient] = weights.data[0]
    right = float((logits.data.argmax(-1) == y).mean())
    print(f"penalty weight {coefficient}: accuracy {right:.3f}, P = {penalties[coefficient]:.2f}")
    assert right > 0.98
assert penalties[0.1] < 0.3 * penalties[0.0]

# %%
# Both models answer correctly, but only the penalty gives each hop its own word.
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), width_ratios=(1, 1.3, 1.3))
plot_attention(
    soft,
    axes[0],
    xlabels=[f"w{t}" for t in a[label == 1][0]],
    ylabels=[f"w{t}" for t in b[label == 1][0]],
    title="decomposable: b attends to a",
)
words = [f"T{t // VALUES + 1}" if t < TOPICS * VALUES else "." for t in x[0]]
for ax, coefficient in zip(axes[1:], maps, strict=True):
    plot_attention(
        maps[coefficient],
        ax,
        xlabels=words,
        ylabels=["hop 1", "hop 2", "hop 3"],
        title=f"penalty weight {coefficient}: P = {penalties[coefficient]:.2f}",
    )
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# What is :math:`P` when all :math:`r` hops put all their weight on the same word? See
# :doc:`/exercises/attention`.
