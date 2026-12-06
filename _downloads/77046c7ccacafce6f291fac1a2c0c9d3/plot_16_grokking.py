r"""
Grokking and Fourier progress measures (Power et al., 2022; Nanda et al., 2023)
===============================================================================

A small network trained on half of all sums :math:`(a + b) \bmod p` memorizes the
training pairs almost at once, then, long after, under weight decay, *generalizes*:
test accuracy jumps from chance to near 1. Nanda et al. reverse engineered the
generalizing solution. The embedding writes each token as waves
:math:`\cos(w_k a), \sin(w_k a)` at a few key frequencies :math:`w_k = 2\pi k / p`, and
the network combines them with trigonometric identities into

.. math::

   \mathrm{logit}(c) \approx \sum_{k \in K} \alpha_k \cos\bigl(w_k (a + b - c)\bigr).

Two *progress measures* track that algorithm while it forms. The *restricted loss*
keeps only the key-frequency components of the logits over :math:`(a, b)`, and the
*excluded loss* removes them and scores the training pairs. The restricted loss falls
steadily through the plateau. The excluded loss rises because memorization is being
replaced by the Fourier circuit, so the late jump in test accuracy is the end of a
gradual process, not a sudden one.

The run is the bundled one: a :class:`~generativeaikit.interpretability.ModularMLP` with 7k
parameters, :math:`p = 31`, 3000 full-batch AdamW steps with weight decay 0.5.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.interpretability import (
    GrokRun,
    fourier_norms,
    key_frequencies,
    logit_table,
    restricted_logits,
    table_loss,
)
from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
from generativeaikit.interpretability.visualizers import plot_fourier_norms, plot_grokking

arrays = checkpoint("grokking")
model = unpack(arrays, "model")
fields = [f for f in GrokRun.__dataclass_fields__ if f != "model"]
run = GrokRun(model=model, **{f: arrays[f] for f in fields})

# %%
# Memorize, then generalize
# -------------------------
# Train accuracy hits 1 within 300 steps while test accuracy is still at chance
# (1/31 is about 0.03). Test accuracy reaches 0.9 only after about 2400 steps.
at = {int(s): i for i, s in enumerate(run.steps)}
memorized = at[300]
grokked = int(run.steps[np.argmax(run.test_accuracy > 0.9)])
print(
    f"step 300: train {run.train_accuracy[memorized]:.2f}, test {run.test_accuracy[memorized]:.2f}"
)
print(f"test accuracy passes 0.9 at step {grokked}; final {run.test_accuracy[-1]:.3f}")
assert run.train_accuracy[memorized] == 1.0 and run.test_accuracy[memorized] < 0.1
assert grokked > 1500 and run.test_accuracy[-1] > 0.95

# %%
# The key frequencies
# -------------------
# Weight decay prunes the embedding towards a few frequencies. The final model's
# norms, recomputed here from its embedding, match the logged last row.
norms = fourier_norms(model.embed.weight.data)
freqs = key_frequencies(model.embed.weight.data)
share = float((np.sort(norms**2)[::-1][:3]).sum() / (norms**2).sum())
print("key frequencies", freqs.tolist(), f"hold {share:.0%} of the embedding's energy")
assert np.allclose(norms, run.frequency_norms[-1], atol=1e-3)
assert freqs.tolist() == run.key_frequencies.tolist()
assert share > 3 / 15

# %%
# Progress measures
# -----------------
# Recompute both measures on the final model. Keeping only three frequencies of the
# logits loses nothing (the restricted loss is below the test loss of the full
# model), while removing them leaves a much worse fit of the very pairs the model
# was trained on.
table = logit_table(model)
restricted = table_loss(restricted_logits(table, freqs))
print(f"full test loss {run.test_loss[-1]:.3f}, restricted loss {restricted:.3f}")
print(f"train loss {run.train_loss[-1]:.3f}, excluded loss {run.excluded_loss[-1]:.3f}")
assert abs(restricted - run.restricted_loss[-1]) < 1e-2
assert restricted < run.test_loss[-1]
assert run.excluded_loss[-1] > 10 * run.train_loss[-1]
# the restricted loss falls through the plateau while test accuracy barely moves
plateau = slice(memorized, at[1500] + 1)
assert np.all(np.diff(run.restricted_loss[plateau]) < 0)
# the excluded loss bottoms out early and rises as the circuit takes over
assert run.excluded_loss[-1] > 3 * run.excluded_loss.min()
assert run.excluded_loss.argmin() < at[1500]

# %%
# Plots
# -----
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
plot_grokking(run, axes[0])
axes[0].set_title("accuracy")
plot_grokking(run, axes[1], measures=True)
axes[1].set_title("losses and progress measures")
plot_fourier_norms(norms, axes[2])
axes[2].set_title(f"embedding norms (key {freqs.tolist()})")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Recompute the restricted loss of the final model with only the single strongest
# frequency, and with the five strongest. How many frequencies does the algorithm
# need?
#
# A worked solution is in :doc:`/exercises/interpretability`.
