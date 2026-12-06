r"""
Wasserstein GAN (2017)
======================

Martin Arjovsky, Soumith Chintala and Léon Bottou pointed out that the
Jensen-Shannon divergence a GAN minimizes is flat when the two distributions
have disjoint supports, so the generator gets no useful gradient. The earth
mover's distance moves smoothly instead. By Kantorovich-Rubinstein duality,

.. math::

   W_1(P, Q) = \sup_{\|f\|_L \le 1} \; \mathbb{E}_{x \sim P} f(x) - \mathbb{E}_{x \sim Q} f(x),

so a critic :math:`f` restricted to be Lipschitz can estimate it. The paper
kept :math:`f` Lipschitz by clipping every weight to :math:`[-c, c]`, which
bounds the Lipschitz constant by some unknown :math:`K`: the critic then
estimates :math:`K \, W_1`.

Compare the distances on the paper's parallel-lines example, then estimate
:math:`W_1` between shifted Gaussians with a weight-clipped critic.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import adversarial as adv
from generativeaikit.adversarial.visualizers import plots

# %%
# Parallel lines
# --------------
# :math:`P_0` is uniform on the segment :math:`\{0\} \times [0, 1]` and
# :math:`P_\theta` on :math:`\{\theta\} \times [0, 1]`. Only :math:`W_1` goes
# to 0 continuously as :math:`\theta \to 0`; JS jumps to :math:`\log 2`, KL to
# infinity and total variation to 1 (example 1 of the paper).

theta = np.linspace(-1.0, 1.0, 201)
lines = adv.parallel_lines(theta)
assert np.allclose(lines.wasserstein, np.abs(theta))
assert np.allclose(lines.jensen_shannon[theta != 0], np.log(2))

# An independent check: with equal numbers of points on both segments, the
# optimal transport plan matches the sorted heights, so the empirical
# :math:`W_1` is the mean length of the matched pairs.
rng = np.random.default_rng(0)
for t in (0.1, 0.5):
    ya, yb = np.sort(rng.uniform(size=4000)), np.sort(rng.uniform(size=4000))
    empirical = np.mean(np.hypot(t, ya - yb))
    print(f"theta {t}: empirical W1 {empirical:.4f}")
    assert abs(empirical - t) < 0.01

# %%
# A weight-clipped critic
# -----------------------
# For :math:`P = N(s, 1)` and :math:`Q = N(0, 1)`, :math:`W_1 = s` (the
# shift), which :func:`~generativeaikit.adversarial.wasserstein_1d` confirms from
# samples. A critic clipped to :math:`c = 0.05` gives values far from
# :math:`s`, but in a fixed ratio: it estimates :math:`K s`.

q = lambda rng, n: rng.normal(0.0, 1.0, (n, 1))  # noqa: E731
shifts, estimates, exact = (0.5, 1.0, 2.0), {}, {}
for s in shifts:
    p = lambda rng, n, s=s: rng.normal(s, 1.0, (n, 1))  # noqa: E731
    estimates[s] = adv.estimate_wasserstein(p, q, steps=300, constraint="weight_clip", seed=0)
    draw = np.random.default_rng(1)
    exact[s] = adv.wasserstein_1d(p(draw, 20000), q(draw, 20000))
    print(f"shift {s}: sample W1 {exact[s]:.3f}, clipped critic {estimates[s].estimate:.4f}")
    assert abs(exact[s] - s) < 0.03
K = [estimates[s].estimate / s for s in shifts]
print("implied K:", np.round(K, 4))
assert max(K) / min(K) < 1.15

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_parallel_lines(lines, ax=axes[0])
plots.plot_curves(
    {f"shift {s}": estimates[s].history for s in shifts}, smooth=10, ax=axes[1]
)  # fmt: skip
axes[1].set_title("clipped critic's gap during training")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Repeat the estimates with ``clip`` 0.01, 0.05 and 0.5. How does the implied
# :math:`K` depend on :math:`c` for this two-hidden-layer critic, and why?
#
# A worked solution is in :doc:`/exercises/adversarial`.
