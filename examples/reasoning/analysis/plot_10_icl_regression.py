r"""
In-context learning as regression (2022)
========================================

Garg et al. trained transformers on prompts :math:`(x_1, f(x_1), \dots, x_k, f(x_k),
x_q)` of random linear functions :math:`f(x) = w \cdot x`, and found that the
trained model's predictions track least squares. Von Oswald et al. then showed that
one linear self-attention layer can implement a gradient step: with keys and queries
reading :math:`x` and values reading :math:`\eta y`,

.. math::

   \sum_j (\eta y_j)\, x_j \cdot x_q = (w_0 - \eta \nabla L(w_0)) \cdot x_q,
   \qquad w_0 = 0.

The bundled three-layer model on four-dimensional problems is compared with both
baselines, and the construction is checked exactly.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.reasoning.visualizers import plots

R = generativeaikit.reasoning
model = R.load_model("icl")

# %%
# The construction is one GD step
# -------------------------------
p = R.regression_prompts(64, 8, 4, seed=1)
eta = 0.1
WQ, WK, WV = R.gd_attention_weights(4, eta)
tokens = np.concatenate([p.x[:, :-1], p.y[:, :-1, None]], axis=-1)
query = np.concatenate([p.x[:, -1], np.zeros((64, 1))], axis=-1)
attention = R.linear_attention(tokens, query, WQ, WK, WV)[:, 0]
gd = R.gd_predictions(p.x, p.y, eta=eta)[:, -1]
print("largest difference:", np.abs(attention - gd).max())
assert np.allclose(attention, gd)

# %%
# The trained transformer against the baselines
# ---------------------------------------------
# Error per dimension against the number of points seen. With four or more points
# least squares solves the noiseless problem and one GD step cannot; the transformer
# falls far below the GD step and approaches least squares as points accumulate.
result = R.compare_icl(model, n=512, seed=3)
for k in (1, 4, 8, 11):
    print(
        f"{k:2d} points: transformer {result.transformer[k]:.3f}  "
        f"least squares {result.least_squares[k]:.3f}  GD {result.gd_step[k]:.3f}"
    )
assert result.transformer[-1] < 0.5 * result.gd_step[-1]
assert result.transformer[-1] < result.transformer[1]

ax = plots.plot_icl_comparison(result)
ax.set_title("in-context linear regression, d = 4")
plt.show()

# %%
# Exercise
# --------
# Find the learning rate :math:`\eta` that minimises the GD-step error with 8 points
# by a grid search, and compare it with ``optimal_gd_rate(8, 4)``.
#
# A worked solution is in :doc:`/exercises/reasoning`.
