r"""
The logit lens and the tuned lens (nostalgebraist, 2020; Belrose et al., 2023)
==============================================================================

A transformer adds to one residual stream, block after block, and decodes only the
last one. The *logit lens* decodes every intermediate stream with the model's own
final norm and unembedding, to watch the prediction form:

.. math::

   \mathrm{LogitLens}(h_\ell) = W_U\,\mathrm{LayerNorm}(h_\ell).

Early layers need not speak the output's language, so the *tuned lens* first maps
each layer with a learned affine translator :math:`A_\ell h + b_\ell` fitted to land
on the final stream, and decodes that. Belrose et al. fit the translators by
minimizing the KL divergence to the final logits; here they are closed-form ridge
regressions in the residual space.

The model is the bundled 3-layer transformer trained to predict legal moves of 6x6
Othello-like games. A prediction is scored by whether its top move is legal.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.interpretability import fit_tuned_lens, logit_lens, othello_task, tuned_lens
from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
from generativeaikit.interpretability.visualizers import plot_curves

model = unpack(checkpoint("othello"), "model")
task = othello_task(600, seed=5)
fit, test = slice(0, 400), slice(400, None)
valid, legal = task.valid[test], task.legal[test]


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def scores(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Legal-top-move rate and KL(final || layer) at each layer, inside games."""
    final = log_softmax(logits[-1])
    rate, kl = [], []
    for layer in logits:
        top = layer.argmax(-1)
        ok = (top < task.pad) & np.take_along_axis(
            legal, np.minimum(top, task.pad - 1)[..., None], -1
        )[..., 0]
        rate.append(ok[valid].mean())
        kl.append((np.exp(final) * (final - log_softmax(layer))).sum(-1)[valid].mean())
    return np.array(rate), np.array(kl)


# %%
# Decode every layer
# ------------------
# The translators are fitted on 400 games and scored on 200 others. Layer 3 is the
# model's output, so both lenses agree there by construction.

lens = fit_tuned_lens(model, task.inputs[fit], mask=task.valid[fit])
logit_rate, logit_kl = scores(logit_lens(model, task.inputs[test]))
tuned_rate, tuned_kl = scores(tuned_lens(model, lens, task.inputs[test]))
print("legal top move: logit", np.round(logit_rate, 3), "tuned", np.round(tuned_rate, 3))
print("KL to final:    logit", np.round(logit_kl, 3), "tuned", np.round(tuned_kl, 3))

# %%
# The prediction sharpens layer by layer under both lenses. The tuned lens is closer
# to the final distribution at every earlier layer: part of what the logit lens
# calls "not yet computed" is only "not yet in the unembedding's basis".

assert np.all(np.diff(logit_kl) < 0) and np.all(np.diff(logit_rate) > 0)
assert abs(logit_kl[-1]) < 1e-10 and abs(tuned_kl[-1]) < 1e-10
assert np.all(tuned_kl[:-1] < logit_kl[:-1])
assert np.all(tuned_rate[:-1] > logit_rate[:-1])

fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
layers = np.arange(len(logit_kl))
plot_curves(layers, {"logit lens": logit_kl, "tuned lens": tuned_kl}, axes[0], "layer", "KL")
plot_curves(layers, {"logit lens": logit_rate, "tuned lens": tuned_rate}, axes[1], "layer", "legal")
axes[1].set_ylabel("top move legal")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Fit the tuned lens on only 20 games. On the 200 test games, is it still closer to
# the final distribution than the logit lens at layer 0?
#
# A worked solution is in :doc:`/exercises/interpretability`.
