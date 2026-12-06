r"""
Coconut: chains of continuous thought (2024)
============================================

Hao et al. let a model reason without writing tokens. At a thought step the last
hidden state :math:`h_t` is fed back as the next input embedding instead of being
decoded,

.. math::

   e_{t+1} = h_t \quad \text{(latent thought)}, \qquad
   e_{t+1} = E[\arg\max_v \, W h_t] \quad \text{(written token)},

and a curriculum replaces the first :math:`s` written steps of a chain by :math:`s`
latent thoughts, training only on the tokens after them. The bundled model was
trained on zero-padded two-digit sums with both scratchpad steps replaced by
thoughts; at this scale the final stage alone suffices, without the curriculum.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.reasoning.visualizers import plots

R = generativeaikit.reasoning
model = R.load_model("coconut")
operands = np.random.default_rng(99).integers(0, 100, size=(300, 2))

# %%
# What the model reads and writes
# -------------------------------
batch = R.latent_batch(operands[:1], 2, latent=2)
print("prompt:", R.decode(batch.prompts[0]), "+ 2 thoughts, then", R.decode(batch.suffix[0]))

# %%
# Thoughts as computation
# -----------------------
# The same weights with 0, 1 or 2 latent thoughts before the answer. Without the
# thoughts the model must answer in one pass, which it was never trained to do;
# with both it is nearly perfect, though it writes no step at all. The mixed-corpus
# model answering directly in tokens is the reference.
acc = {f"{k} thoughts": R.latent_accuracy(model, operands, 2, latent=k) for k in (0, 1, 2)}
problems = [f"{a}+{b}=" for a, b in operands.tolist()]
acc["direct, tokens"] = R.accuracy(R.load_model("mixed"), problems)
for name, a in acc.items():
    print(f"{name:15s} {a:.3f}")
assert acc["2 thoughts"] > 0.95
assert acc["2 thoughts"] > acc["direct, tokens"] + 0.5 > acc["0 thoughts"] + 0.5

table = R.AccuracyTable(np.array([2]), {k: np.array([v]) for k, v in acc.items()})
ax = plots.plot_accuracy_bars(table)
ax.set_title("two-digit addition in latent space")
plt.show()

# %%
# Exercise
# --------
# Train a fresh ``LatentLM`` with ``train_coconut`` on ``stages=[0, 1, 2]`` and on
# ``stages=[2]`` for the same total number of steps. Which reaches higher latent
# accuracy?
#
# A worked solution is in :doc:`/exercises/reasoning`.
