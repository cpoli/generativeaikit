r"""
Double descent (2019)
=====================

Belkin, Hsu, Ma and Mandal reconciled the textbook U-shaped bias-variance curve with
the practice of training ever-larger networks. Past the *interpolation threshold*, where
the model first fits the training data exactly, the test error falls again. For
regression on :math:`p` random features :math:`\phi(x) = \mathrm{relu}(Wx)/\sqrt p` with
the minimum-norm solution

.. math::

   \hat\theta = \Phi^{+} y =
   \operatorname*{arg\,min}_{\theta:\ \Phi\theta = y} \|\theta\|_2
   \quad (p \ge n),

the test error peaks at :math:`p = n`, where the only interpolant has to bend wildly to
pass through the noise, and declines as more features let the norm shrink.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.scaling.visualizers import plots

sc = generativeaikit.scaling
features = np.union1d(np.geomspace(4, 2000, 24).astype(int), [40])
curve = sc.random_features_curve(features, n_train=40, noise=0.1, trials=30, seed=0)

# %%
# Two descents
# ------------
# The first minimum is the classical sweet spot; the peak sits at the threshold; the
# overparameterized regime ends lower than the classical minimum.

under = curve.features < curve.n_train
peak = int(np.argmax(curve.test_error))
classical = float(np.min(curve.test_error[under]))
print(
    f"classical minimum {classical:.3f}; peak {curve.test_error[peak]:.2f} at "
    f"p = {curve.features[peak]}; widest {curve.test_error[-1]:.3f}"
)
assert 0.7 * curve.n_train <= curve.features[peak] <= 1.4 * curve.n_train
assert curve.test_error[peak] > 5 * classical and curve.test_error[-1] < classical
assert np.all(curve.train_error[curve.features >= curve.n_train] < 1e-12)

fig, ax = plt.subplots(figsize=(6, 4))
plots.plot_double_descent(curve, ax, title="random ReLU features, n = 40")
ax.set_ylim(1e-2, None)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Add ridge regularization, :math:`\theta = (\Phi^\top\Phi + \lambda I)^{-1}\Phi^\top y`,
# with :math:`\lambda = 10^{-2}`. What happens to the peak? (Nakkiran et al. 2021 showed
# that optimally tuned ridge removes it.)
#
# A worked solution is in :doc:`/exercises/scaling`.
