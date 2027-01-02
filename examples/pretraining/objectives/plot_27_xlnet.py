r"""
Permutation language modelling (XLNet, 2019)
============================================

BERT sees both sides of a gap but fills several masked tokens independently. A
left-to-right model respects their dependence but sees one side only. XLNet
trains a left-to-right loss over random *orders* :math:`z` of the positions:

.. math::

   \mathbb{E}_z \Bigl[ -\sum_i \log p(x_{z_i} \mid x_{z_1}, \dots, x_{z_{i-1}}) \Bigr].

The text is not shuffled: only the attention mask changes. Predicting
:math:`x_{z_i}` needs a state that knows the position and not the token, hence
the second, *query* stream of attention.

One trained model is asked here to fill a gap of four characters in three ways:
from the left only, from both sides but each character alone (as BERT does), and
from both sides one character after another.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.pretraining.systems.permutation import (
    PermutationLM,
    permutation_loss,
    permutation_masks,
)
from generativeaikit.pretraining.utils import shakespeare_ids, windows

T, GAP = 24, np.arange(10, 14)

tok, ids = shakespeare_ids("train")
_, val = shakespeare_ids("val")
test = windows(val, T, 512, np.random.default_rng(1))

# %%
# Train on a new order at every step
# ----------------------------------

model = PermutationLM(tok.vocab_size, 48, 2, 4, T, seed=0)
opt = nn.AdamW(model.parameters(), lr=3e-3)
rng = np.random.default_rng(0)
for _ in range(2000):
    opt.zero_grad()
    permutation_loss(model, windows(ids, T, 16, rng), rng.permutation(T)).backward()
    opt.step()

# %%
# The query stream never sees its own token
# -----------------------------------------

order = rng.permutation(T)
changed = test[:1].copy()
changed[0, 5] = (changed[0, 5] + 1) % tok.vocab_size
with nn.no_grad():
    moved = np.abs(model(test[:1], order).data - model(changed, order).data).max(axis=(0, 2))
later = np.argsort(order) > np.argsort(order)[5]
assert np.all(moved[~later] == 0) and np.all(moved[later] > 0)

# %%
# Three ways to fill a gap
# ------------------------


def gap_loss(order, blocked=None):
    """Mean loss on the four characters of the gap, in nats per character."""
    with nn.no_grad():
        logp = nn.log_softmax(model(test, order, blocked), axis=-1).data
    picked = np.take_along_axis(logp[:, GAP], test[:, GAP, None], axis=-1)
    return -picked.mean(axis=(0, 2))


outside = np.setdiff1d(np.arange(T), GAP)
both = np.concatenate([outside, GAP])
alone = np.zeros((T, T), dtype=bool)
alone[np.ix_(GAP, GAP)] = True  # the characters of the gap cannot see each other

losses = {
    "left side only": gap_loss(np.arange(T)),
    "both sides,\neach alone (BERT)": gap_loss(both, alone),
    "both sides,\nin turn (XLNet)": gap_loss(both),
}
for name, loss in losses.items():
    print(f"{' '.join(name.split()):35s} {loss.mean():.3f} nats per character")

left, independent, joint = (loss.mean() for loss in losses.values())
assert joint < left - 0.15  # the right side helps
assert joint < independent - 0.3  # and so do the other characters of the gap

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
content, query = permutation_masks(np.array([2, 0, 3, 1]))
axes[0].imshow((~content).astype(int) + (~query), cmap="Blues", vmin=0, vmax=3)
axes[0].set(
    xticks=range(4),
    yticks=range(4),
    xlabel="position attended to",
    ylabel="position predicted",
    title="Order 2, 0, 3, 1\n(pale: content stream only)",
)
for (i, j), q in np.ndenumerate(~query):
    if q or i == j:
        axes[0].text(j, i, "both" if q else "self", ha="center", va="center")
bars = axes[1].bar(list(losses), [loss.mean() for loss in losses.values()], color="C0")
axes[1].bar_label(bars, fmt="%.2f")
axes[1].set(
    ylabel="held-out nats per character", ylim=(0, 3.3), title="Filling a gap of 4 characters"
)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The order changes what each token is conditioned on. For a sequence of
# :math:`T` tokens, how many different contexts can one token be predicted from
# across all orders, and how many under a left-to-right model?
#
# A worked solution is in :doc:`/exercises/pretraining`.
