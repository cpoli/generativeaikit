r"""
FFJORD and Hutchinson's trace estimator (2018)
==============================================

The exact trace in a neural ODE costs one Jacobian column per dimension. Will
Grathwohl, Ricky Chen, Jesse Bettencourt, Ilya Sutskever and David Duvenaud
replaced it with Hutchinson's (1989) estimator, which needs one vector-Jacobian
or Jacobian-vector product:

.. math::

   \operatorname{tr} J = \mathbb E_\varepsilon\big[\varepsilon^\top J
   \varepsilon\big] \quad\text{whenever}\quad \mathbb E[\varepsilon
   \varepsilon^\top] = I .

FFJORD holds one Rademacher :math:`\varepsilon` fixed over each solve, so the
log-likelihood estimate is unbiased and the ODE stays smooth in :math:`t`.
:class:`~generativeaikit.flows.CNF` with ``trace="hutchinson"`` does this, with fixed-step
RK4 and direct backpropagation through the solver (no adjoint).
"""

# %%
import itertools

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets, flows
from generativeaikit import neural as nn
from generativeaikit.flows.visualizers import plots

# %%
# The estimator is unbiased
# -------------------------
# In two dimensions there are only four Rademacher vectors, so the expectation
# can be taken exactly. Gaussian probes are unbiased too, with a larger variance:
# for Rademacher probes the diagonal of :math:`J` contributes no noise at all.

field = flows.TanhMLP([2, 16, 2], time=True, rng=0)
pts = np.random.default_rng(0).normal(size=(5, 2))
exact = field.trace(nn.Tensor(pts), 0.3).data
signs = [np.array(e, dtype=float) for e in itertools.product((-1.0, 1.0), repeat=2)]
mean = np.mean([flows.hutchinson_trace(field, pts, 0.3, e).data for e in signs], axis=0)
print(f"exact trace     {np.round(exact, 4)}")
print(f"mean over signs {np.round(mean, 4)}")
assert np.allclose(mean, exact)

gen = np.random.default_rng(1)
draws = {
    "Rademacher": [
        flows.hutchinson_trace(field, pts, 0.3, flows.rademacher((5, 2), gen)).data
        for _ in range(2000)
    ],
    "Gaussian": [
        flows.hutchinson_trace(field, pts, 0.3, gen.normal(size=(5, 2))).data for _ in range(2000)
    ],
}
for name, d in draws.items():
    d = np.asarray(d)
    print(
        f"{name:10s} mean error {np.max(np.abs(d.mean(0) - exact)):.3f}  std {d.std(0).mean():.3f}"
    )
    assert np.max(np.abs(d.mean(0) - exact)) < 4 * d.std(0).max() / np.sqrt(len(d))
assert np.asarray(draws["Rademacher"]).std(0).mean() < np.asarray(draws["Gaussian"]).std(0).mean()

# %%
# Training with the stochastic trace
# ----------------------------------
# Fit the same moons as the neural ODE example with the estimator, then score the
# trained field with the exact trace. The noisy training loss tracks the exact
# negative log-likelihood.

x = datasets.moons(1000, seed=0).x
x = (x - x.mean(0)) / x.std(0)
ffjord = flows.CNF(2, hidden=[32, 32], steps=8, trace="hutchinson", rng=0)
fit = flows.fit_flow(ffjord, x, steps=700, batch=128, lr=1e-2, seed=0)
scored = flows.CNF(2, steps=8, field=ffjord.field, trace="exact", rng=0)
nll = float(-flows.log_prob(scored, x).data.mean())
print(f"last 50 noisy losses {fit.losses[-50:].mean():.3f}, exact NLL {nll:.3f}")
assert nll < fit.losses[0] - 0.5
assert abs(fit.losses[-50:].mean() - nll) < 0.15

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
axes[0].hist([np.asarray(d)[:, 0] for d in draws.values()], bins=30, label=list(draws))
axes[0].axvline(exact[0], color="k", linestyle="--", label="exact")
axes[0].set(title="Trace estimates at one point", xlabel="estimate")
axes[0].legend()
plots.plot_density(lambda a: flows.log_prob(scored, a).data, lim=3, n=60, ax=axes[1])
axes[1].set_title("FFJORD density (exact trace)")
plots.plot_curves({"Hutchinson loss": fit.losses}, ax=axes[2])
axes[2].axhline(nll, color="k", linestyle="--")
axes[2].set_title("Training NLL")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Average ``k`` Rademacher probes per solve instead of one. How does the standard
# deviation of the estimate scale with ``k``, and at what ``k`` does the
# estimator cost as much as the exact trace in ``d`` dimensions?
#
# A worked solution is in :doc:`/exercises/flows`.
