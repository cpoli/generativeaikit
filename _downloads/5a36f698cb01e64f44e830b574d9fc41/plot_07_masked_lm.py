r"""
Masked language modelling (BERT, 2018)
======================================

A left-to-right language model sees only the past. Devlin et al. wanted an
encoder that reads both directions at once, which next-token prediction
cannot train (each token would see itself). They masked 15% of the tokens
and predicted only those:

.. math::

   \mathcal{L}_\text{MLM} = -\sum_{t \in M} \log p_\theta(x_t \mid \tilde x),

where :math:`\tilde x` replaces 80% of the chosen positions with ``[MASK]``,
10% with a random token and leaves 10% alone, so the encoder cannot assume
that a visible token is always the right one.

Train the same Transformer on the same masked objective twice, once
bidirectional and once with a causal mask (BERT's "left-to-right" ablation),
and compare the held-out loss on the masked positions as training goes on.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit import pretraining as pt
from generativeaikit.pretraining.utils import shakespeare_ids, windows
from generativeaikit.pretraining.visualizers import plot_objective

T, STEPS = 16, 2000
checks = np.arange(250, STEPS + 1, 250)

tok, ids = shakespeare_ids("train")
_, val = shakespeare_ids("val")
specials = pt.special_tokens(tok.vocab_size)
held_out = pt.mask_tokens(windows(val, T, 256, np.random.default_rng(3)), specials, seed=3)

# %%
# The collator
# ------------

batch = pt.mask_tokens(windows(ids, T, 4, np.random.default_rng(0)), specials, seed=0)
print(f"fraction of positions with a target: {batch.predicted_fraction:.3f}")
assert abs(batch.predicted_fraction - round(0.15 * T) / T) < 1e-12
plot_objective(batch)
plt.show()


# %%
# Bidirectional against left-to-right
# -----------------------------------


def train(causal):
    model = pt.TinyTransformer(specials.size, 32, 2, 4, T, causal=causal, seed=0)
    opt = nn.AdamW(model.parameters(), lr=3e-3)
    rng = np.random.default_rng(0)
    held = []
    for step in range(1, STEPS + 1):
        opt.zero_grad()
        loss = pt.objective_loss(
            model, pt.mask_tokens(windows(ids, T, 16, rng), specials, seed=rng)
        )
        loss.backward()
        opt.step()
        if step in checks:
            with nn.no_grad():
                held.append(pt.objective_loss(model, held_out).item())
    return np.array(held)


curves = {
    name: train(causal) for name, causal in (("bidirectional", False), ("left-to-right", True))
}
for name, held in curves.items():
    print(f"{name:14s} held-out masked-token loss", held.round(3))
bi, ltr = curves.values()
# Bidirectional attention is slower to get going...
assert bi[0] > ltr[0]
# ...but context on both sides makes a hidden character much easier to guess.
assert bi[-1] < ltr[-1] - 0.15

fig, ax = plt.subplots(figsize=(6, 3.6))
for name, held in curves.items():
    ax.plot(checks, held, "o-", label=name)
ax.set_xlabel("step")
ax.set_ylabel("held-out masked-token loss")
ax.legend()
ax.set_title("Same objective, same data, two attention masks")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Only 15% of the positions carry a loss. Train the bidirectional model with
# ``rate=0.4`` and compare the held-out loss at 15% masking. Does masking
# more help at this scale?
#
# A worked solution is in :doc:`/exercises/pretraining`.
