r"""
Predictability minimization (1992)
==================================

Jürgen Schmidhuber trained an encoder against a set of predictors. Each code
unit :math:`c_i` has a predictor :math:`P_i` that sees the other units and
guesses it; the predictors minimize their error and the encoder maximizes it,
while a decoder keeps the code informative:

.. math::

   \min_{E, D} \max_{P}\; \mathbb{E}\,\|D(c) - x\|^2
   - \lambda \sum_i \mathbb{E}\,(P_i(c_{-i}) - c_i)^2, \qquad c = E(x).

At the equilibrium no unit can be predicted from the others, so the code is
*factorial*: :math:`p(c) = \prod_i p(c_i)`. It is a minimax game between a
representation and its adversaries, twenty-two years before GANs, although
here nothing is generated.

Find the two hidden binary factors behind four 6-dimensional patterns.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import adversarial as adv
from generativeaikit.adversarial.visualizers import plots

x = adv.factor_patterns(2, 6, seed=0)
print(np.round(x, 2))

# %%
# With and without the adversary
# ------------------------------
# ``weight`` is :math:`\lambda`. With ``weight=0`` the model is a plain
# autoencoder: it reconstructs the patterns, but nothing stops one code unit
# from being a function of the other.

pm = adv.predictability_minimization(x, code_dim=2, steps=800, weight=0.1, seed=3)
ae = adv.predictability_minimization(x, code_dim=2, steps=800, weight=0.0, seed=3)
print("PM codes:\n", np.round(pm.codes, 3))
print("autoencoder codes:\n", np.round(ae.codes, 3))
print(f"prediction error  PM {pm.prediction_error[-1]:.3f}  AE {ae.prediction_error[-1]:.3f}")
binary = (pm.codes > 0.5).astype(int)
assert len({tuple(r) for r in binary}) == 4
assert pm.reconstruction_error[-1] < 0.01
assert ae.prediction_error[-1] < 0.2 < pm.prediction_error[-1]

# %%
# An independent check
# --------------------
# The four binary codes occupy every corner of the square, so the empirical
# joint is uniform and equals the product of its marginals. Count it directly,
# and compare the predictors' error with the variance of a fair bit, 1/4, the
# best any predictor can do on an independent unit.

joint = np.zeros((2, 2))
for a, b in binary:
    joint[a, b] += 0.25
assert np.allclose(joint, np.outer(joint.sum(1), joint.sum(0)))
assert adv.multi_information(pm.codes) < 1e-10
assert abs(pm.prediction_error[-1] - binary[:, 0].var()) < 0.01

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.scatter(*pm.codes.T, s=80, label="predictability minimization")
ax1.scatter(*ae.codes.T, s=80, marker="x", label="autoencoder")
ax1.set(xlim=(-0.05, 1.05), ylim=(-0.05, 1.05), xlabel="$c_1$", ylabel="$c_2$")
ax1.set_title("Codes of the four patterns")
ax1.legend()
plots.plot_curves(
    {"PM": pm.prediction_error, "autoencoder": ae.prediction_error}, smooth=10, ax=ax2
)
ax2.axhline(0.25, color="grey", ls=":", label="chance (1/4)")
ax2.set(xlabel="step", ylabel="predictor error")
ax2.set_title("The predictors lose the game")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Use ``adv.factor_patterns(3, 8)`` and ``code_dim=3``. Does predictability
# minimization still find a factorial code of eight corners? Compare
# ``adv.multi_information`` for ``weight`` 0 and 0.1.
#
# A worked solution is in :doc:`/exercises/adversarial`.
