r"""
Model collapse from training on generated data (2023)
=====================================================

Text on the web is increasingly written by models, and the next model trains on
it. Shumailov et al. trained each generation on the output of the one before and
found that the tails of the distribution vanish first, then the rest.

The simplest case is a Gaussian fitted by maximum likelihood to :math:`n`
samples of its predecessor. Each fit is low by a factor :math:`1 - 1/n` on
average, and the errors compound:

.. math::

   \mathbb{E}[\sigma_t^2] = (1 - 1/n)^{t+1} \sigma^2.

In a bigram model of Shakespeare, a pair of characters that one generation
happens not to write is gone for good. Gerstgrasser et al. (2024) pointed out
that the collapse depends on *replacing* the data: when generated text is added
to the real text instead, the damage stays bounded.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.pretraining.systems.collapse import gaussian_collapse, ngram_collapse
from generativeaikit.pretraining.utils import shakespeare_ids

# %%
# A Gaussian forgets its variance
# -------------------------------
# The mean needs many runs: a few lucky ones keep a large variance while most
# shrink much faster.

n, generations = 50, 100
replace = gaussian_collapse(n, generations, runs=20_000, seed=0).mean(axis=0)
accumulate = gaussian_collapse(n, generations, runs=2000, policy="accumulate", seed=0).mean(axis=0)
theory = (1 - 1 / n) ** (np.arange(generations + 1) + 1)
print(f"variance after {generations} generations: {replace[-1]:.3f} (theory {theory[-1]:.3f}),")
print(f"  with the real data kept: {accumulate[-1]:.3f}")
assert np.allclose(replace, theory, atol=0.03)
assert accumulate[-1] > 0.9

# %%
# A language model forgets its rare pairs
# ---------------------------------------

tok, ids = shakespeare_ids("train")
_, val = shakespeare_ids("val")
runs = {
    policy: ngram_collapse(ids[:20_000], val, tok.vocab_size, 20, policy=policy, seed=0)
    for policy in ("replace", "accumulate")
}
for policy, run in runs.items():
    print(f"{policy:10s} loss {run.loss[0]:.3f} -> {run.loss[-1]:.3f}", end=", ")
    print(f"distinct pairs {run.distinct[0]} -> {run.distinct[-1]}")
old, new = runs["replace"], runs["accumulate"]
assert np.all(np.diff(old.distinct) <= 0)  # a lost pair never returns
assert old.distinct[-1] < 0.6 * old.distinct[0]
assert new.distinct[-1] == new.distinct[0]
assert old.loss[-1] - old.loss[0] > 5 * (new.loss[-1] - new.loss[0])

fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
axes[0].plot(replace, label="replace")
axes[0].plot(accumulate, label="accumulate")
axes[0].plot(theory, "k:", label=r"$(1 - 1/n)^{t+1}$")
axes[0].set(ylabel="fitted variance", ylim=(0, 1.1), title=f"Gaussian, n = {n}")
for policy, run in runs.items():
    axes[1].plot(run.distinct, label=policy)
    axes[2].plot(run.loss, label=policy)
axes[1].set(ylabel="distinct pairs", ylim=(0, None), title="Bigram model: what it can say")
axes[2].set(ylabel="nats per character", title="Bigram model: loss on real text")
for ax in axes:
    ax.set_xlabel("generation")
axes[0].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Use the unbiased variance estimate, with :math:`n - 1` in the denominator, so
# that :math:`\mathbb{E}[\sigma_t^2] = \sigma^2` at every generation. Does this
# prevent collapse? Look at the median over runs as well as the mean.
#
# A worked solution is in :doc:`/exercises/pretraining`.
