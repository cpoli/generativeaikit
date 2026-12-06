r"""
Grokking: generalization beyond overfitting on small algorithmic datasets (2022)
================================================================================

Power, Burda, Edwards, Babuschkin and Misra trained small Transformers on tables of a
binary operation, :math:`a \circ b \bmod p`, with only part of the table for training.
The networks memorized the training half quickly and then, long after, the validation
accuracy jumped from chance to perfect. Weight decay was the strongest lever: without
it the jump often never came. The curve is a scaling phenomenon in *steps*:

.. math::

   t_{\text{val}} \gg t_{\text{train}}, \qquad
   \text{AdamW: } \theta \leftarrow \theta - \eta\,(\hat m / \sqrt{\hat v} + \lambda\,\theta).

Here :math:`a + b \bmod 31` with 40 % of the 961 pairs for training, with
:math:`\lambda = 1` and :math:`\lambda = 0`; both 6000-step runs are in the
``grokking`` checkpoint. Why the network generalizes (it learns Fourier features of
the residues) belongs to :mod:`generativeaikit.interpretability`.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.scaling.visualizers import plots

sc = generativeaikit.scaling
decay, plain = sc.checkpoint_grokking("wd1"), sc.checkpoint_grokking("wd0")

# %%
# Memorize first, generalize later
# --------------------------------
# Both runs fit the training pairs within a few hundred steps. Only the decayed run
# then generalizes, and its weight norm turns down as it does: weight decay keeps
# pushing towards the smaller-norm solution that also fits, and that solution is the
# algorithm. The undecayed weights keep growing on the memorizing solution. The decayed
# run's late dips are the loss spikes (slingshots) that constant-rate Adam shows
# after fitting.

for name, run in (("weight decay 1", decay), ("no weight decay", plain)):
    late = np.median(run.val_acc[run.steps >= 3000])
    print(
        f"{name}: train >= 99 % at step {run.first_step('train')}, "
        f"validation at {run.first_step('val')}; median late validation {late:.2f}; "
        f"weight norm {run.weight_norm[0]:.1f} -> {np.max(run.weight_norm):.1f}"
    )
assert 0 < decay.first_step("train") < 500 and 0 < plain.first_step("train") < 500
assert decay.first_step("val") > 2 * decay.first_step("train")
assert plain.first_step("val") == -1
assert np.median(decay.val_acc[decay.steps >= 3000]) > 0.95
assert np.max(plain.val_acc) < 0.5
assert np.max(plain.weight_norm) > 1.5 * np.max(decay.weight_norm)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
plots.plot_grokking(decay, axes[0], title="weight decay 1")
plots.plot_grokking(plain, axes[1], title="no weight decay")
for run, label, colour in ((decay, "decay 1", "#2563eb"), (plain, "decay 0", "#94a3b8")):
    axes[2].semilogx(np.maximum(run.steps, 1), run.weight_norm, c=colour, label=label)
axes[2].set(xlabel="step", ylabel="weight norm", title="parameter norm")
axes[2].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Using only ``decay.train_loss`` and ``decay.val_loss``, find the step where the
# validation loss is largest. Does it come before or after the training accuracy
# reaches 99 %?
#
# A worked solution is in :doc:`/exercises/scaling`.
