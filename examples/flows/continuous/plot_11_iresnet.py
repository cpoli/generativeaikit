r"""
Invertible residual networks (2019)
===================================

Jens Behrmann, Will Grathwohl, Ricky Chen, David Duvenaud and Jörn-Henrik
Jacobsen showed that an ordinary residual block :math:`z = x + g(x)` is
invertible when :math:`g` is a contraction, :math:`\operatorname{Lip}(g) < 1`.
Spectral normalization enforces it, the inverse is the fixed point of
:math:`x \leftarrow z - g(x)`, and the log-determinant is a power series:

.. math::

   \log \det(I + J_g) = \sum_{k \ge 1} \frac{(-1)^{k+1}}{k}
   \operatorname{tr}\big(J_g^k\big), \qquad
   \Big|\text{tail after } n \text{ terms}\Big| \le d\,\frac{c^{n+1}}{n + 1}
   \frac{1}{1 - c}.

:class:`~generativeaikit.flows.ResidualFlow` uses exact singular values for the
normalization and the exact trace of each power (the paper uses power
iteration and Hutchinson's estimator, which matter only in high dimension).
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets, flows
from generativeaikit.flows.visualizers import plots

x = datasets.moons(1000, seed=0).x
x = (x - x.mean(0)) / x.std(0)

# %%
# Truncating the series
# ---------------------
# The error of the truncated series against central differences falls
# geometrically in the number of terms, faster for a smaller Lipschitz bound.

terms = np.arange(1, 13)
errors = {}
for c in (0.5, 0.9):
    block = flows.ResidualFlow(2, hidden=[32], lipschitz=c, rng=0)
    brute = flows.brute_force_log_det(lambda a, b=block: b.forward(a).data, x[:100])
    errs = []
    for n in terms:
        block.terms = int(n)
        errs.append(float(np.max(np.abs(block.log_det(x[:100]).data - brute))))
    errors[f"Lip(g) = {c}"] = np.asarray(errs)
    print(f"c = {c}: error after 1, 6, 12 terms {errs[0]:.1e} {errs[5]:.1e} {errs[11]:.1e}")
    assert errs[11] < 1e-2 * errs[0]
assert errors["Lip(g) = 0.5"][5] < errors["Lip(g) = 0.9"][5]

# %%
# A residual flow on moons
# ------------------------
# Four blocks with ten terms each, fitted by maximum likelihood. The inverse is
# a fixed-point iteration, so the round trip is exact to the iteration's
# tolerance, not by construction as in a coupling layer.

flow = flows.FlowSequence([flows.ResidualFlow(2, hidden=[32, 32], rng=i) for i in range(4)])
fit = flows.fit_flow(flow, x, steps=800, batch=128, lr=5e-3, seed=0)
nll = float(-flows.log_prob(flow, x).data.mean())
print(f"NLL {fit.losses[0]:.3f} -> {nll:.3f}, {flow.num_parameters()} parameters")
assert nll < fit.losses[0] - 0.2
assert np.allclose(flow.inverse(flow.forward(x[:50])).data, x[:50], atol=1e-8)
ld = flow.log_det(x[:50]).data
brute = flows.brute_force_log_det(lambda a: flow.forward(a).data, x[:50])
print(f"largest log-det error {np.max(np.abs(ld - brute)):.1e}")
assert np.allclose(ld, brute, atol=1e-2)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for name, e in errors.items():
    axes[0].semilogy(terms, e, marker="o", label=name)
axes[0].set(title="Power-series error", xlabel="terms", ylabel="max |error|")
axes[0].legend()
plots.plot_density(lambda a: flows.log_prob(flow, a).data, lim=3, n=60, ax=axes[1])
axes[1].set_title("Residual flow density")
plots.plot_samples_2d(flows.sample(flow, 1000, seed=1), real=x, ax=axes[2])
axes[2].set_title("Samples")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Derive the tail bound above from :math:`|\operatorname{tr} J^k| \le d\,c^k`
# and check it against the measured errors for :math:`c = 0.9`.
#
# A worked solution is in :doc:`/exercises/flows`.
