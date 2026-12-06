r"""
CycleGAN: translation without pairs (2017)
==========================================

Jun-Yan Zhu, Taesung Park, Phillip Isola and Alexei Efros removed pix2pix's
need for aligned pairs. Two generators :math:`G: X \to Y` and
:math:`F: Y \to X` are trained against discriminators :math:`D_Y` and
:math:`D_X`, and a *cycle-consistency* loss asks each round trip to return
its input:

.. math::

   \mathcal{L} = \mathcal{L}_{GAN}(G, D_Y) + \mathcal{L}_{GAN}(F, D_X)
   + \lambda \big( \mathbb{E}_x \|F(G(x)) - x\|_1
   + \mathbb{E}_y \|G(F(y)) - y\|_1 \big), \qquad \lambda = 10.

The adversarial terms make :math:`G(x)` look like a member of :math:`Y`; the
cycle term makes it keep enough of :math:`x` to be inverted. Neither says
*which* member of :math:`Y`: any invertible map onto :math:`Y` satisfies both.

Translate 8x8 digits into inverted digits drawn from a different sample, so no
image of one domain has a partner in the other, and compare two seeds.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import adversarial as adv
from generativeaikit import datasets
from generativeaikit.adversarial.visualizers import plots

# %%
# Two unpaired domains
# --------------------
# :math:`X` is white-on-black digits and :math:`Y` black-on-white digits from
# another seed. The "intended" translation is :math:`G(x) = 1 - x`, which
# nothing in the loss names.

X = datasets.digits(1024, 8, seed=0).images[:, None]
Y = 1 - datasets.digits(1024, 8, seed=1).images[:, None]
runs = {s: adv.train_cyclegan(X, Y, steps=600, eval_size=64, seed=s) for s in (0, 1)}

# %%
# What each run learned
# ---------------------
# An independent check on the returned images: the round trip error
# :math:`|F(G(x)) - x|`, the mean brightness of :math:`G(x)` against that of
# :math:`Y`, and the correlation of :math:`G(x)` with the intended
# :math:`1 - x`.

target = 1 - X[:64]
stats = {}
for s, r in runs.items():
    cycle = np.abs(r.reconstructed - X[:64]).mean()
    corr = np.corrcoef(r.translated.ravel(), target.ravel())[0, 1]
    stats[s] = corr
    print(f"seed {s}: cycle error {cycle:.3f}, brightness {r.translated.mean():.2f} "
          f"(Y {Y.mean():.2f}), correlation with 1 - x {corr:.2f}")  # fmt: skip
    assert cycle < 0.1
    assert abs(r.translated.mean() - Y.mean()) < 0.1
    assert r.cycle[-50:].mean() < 0.5 * r.cycle[:10].mean()
assert stats[0] > 0.9
assert abs(stats[1]) < 0.3

# %%
# Both runs invert their round trip and produce images as bright as
# :math:`Y`. Seed 0 found the intended inversion; seed 1 found another
# invertible map onto bright images that :math:`F` can undo, and the loss
# cannot tell them apart. This is the ambiguity Zhu et al. discuss: the cycle
# constraint narrows the set of maps but does not pick one.

fig, axes = plt.subplots(1, 4, figsize=(15, 4))
plots.plot_image_grid(X[:16], columns=4, ax=axes[0])
axes[0].set_title("x")
plots.plot_image_grid(runs[0].translated[:16], columns=4, ax=axes[1])
axes[1].set_title(f"G(x), seed 0 (corr {stats[0]:.2f})")
plots.plot_image_grid(runs[1].translated[:16], columns=4, ax=axes[2])
axes[2].set_title(f"G(x), seed 1 (corr {stats[1]:.2f})")
plots.plot_image_grid(runs[1].reconstructed[:16], columns=4, ax=axes[3])
axes[3].set_title("F(G(x)), seed 1")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Set ``cycle_weight=0`` with seed 0. Do the translations still look like
# members of :math:`Y`? Do they still depend on their input?
#
# A worked solution is in :doc:`/exercises/adversarial`.
