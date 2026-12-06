r"""
Inception Score (2016)
======================

Salimans, Goodfellow, Zaremba, Cheung, Radford and Chen scored image
generators with a pretrained Inception classifier: each sample should be
classified confidently, and the samples together should cover many classes,

.. math::

   \mathrm{IS} = \exp\Big(\mathbb{E}_x\, \mathrm{KL}\big(p(y \mid x) \,\|\, p(y)\big)\Big)
   = \exp\big(H(y) - \mathbb{E}_x H(y \mid x)\big).

It lies between 1 and the number of classes.

**Stand-in for Inception.** There are no images here. Samples are points
from a Gaussian mixture in :math:`\mathbb{R}^6`, and the "classifier" is
the exact Bayes posterior over the six mixture components.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.evaluation.visualizers import plots

ev = generativeaikit.evaluation
means = 4.0 * np.eye(6)
scale = 0.6


def score(x: np.ndarray) -> float:
    return ev.inception_score(ev.class_posteriors(x, means, scale), splits=10).mean


# %%
# Mode dropping and blur
# ----------------------
# A generator that covers fewer modes scores lower. So does a "blurry" one,
# whose samples are pulled a fraction ``t`` of the way to the average of all
# classes, where the classifier cannot tell them apart.

modes = np.arange(1, 7)
by_modes = [score(ev.gaussian_mixture_features(3000, means[:m], scale, seed=0).x) for m in modes]
blurs = np.linspace(0.6, 0.95, 8)
sharp = ev.gaussian_mixture_features(3000, means, scale, seed=1).x
centre = means.mean(0)
by_blur = [score((1 - t) * sharp + t * centre) for t in blurs]
print("IS by number of modes:", np.round(by_modes, 2))
print("IS by blur t:", np.round(by_blur, 2))
assert np.all(np.diff(by_modes) > 0) and np.all(np.diff(by_blur) < 0) and by_blur[-1] < 2
assert 5.5 < by_modes[-1] <= 6

# %%
# An independent check
# --------------------
# The entropy form :math:`\exp(H(y) - \mathbb{E} H(y \mid x))` gives the
# same number as the KL form.

probs = ev.class_posteriors(ev.gaussian_mixture_features(2000, means, 1.0, seed=2).x, means, scale)
marg = probs.mean(0)
h_y = -(marg * np.log(marg)).sum()
h_cond = -(probs * np.log(np.clip(probs, 1e-300, None))).sum(1).mean()
assert abs(np.exp(h_y - h_cond) - ev.inception_score(probs).mean) < 1e-9

fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
plots.plot_curves(modes, {"IS": np.array(by_modes)}, "modes covered", "Inception Score", ax=axes[0])
plots.plot_curves(blurs, {"IS": np.array(by_blur)}, "blur t", "Inception Score", ax=axes[1])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The Inception Score never looks at real data. Build a generator that
# outputs only the six mixture means, with no variation at all, and show that
# it gets the maximum score.
#
# A worked solution is in :doc:`/exercises/evaluation`.
