r"""
Exact flow linear attention (2026)
==================================

Lei, Zhang and Poria read the delta rule as one explicit Euler step of the gradient
flow :math:`\dot S = -k^\top(kS - v)` of the associative loss. That flow is linear and
rank one, so it can be integrated exactly for a time :math:`\beta`:

.. math::

   S_t = S_{t-1} + \alpha_t\, k_t^\top\big(v_t - k_t S_{t-1}\big), \qquad
   \alpha_t = \frac{1 - e^{-\beta_t \lambda_t}}{\lambda_t},\; \lambda_t = \lVert k_t\rVert^2 .

The Euler step overshoots when :math:`\beta\lambda > 2` and the state blows up; the
exact step never does, and keeps the delta rule's chunked parallel form.

Check the closed form against a fine ODE solve, then compare stability and recall.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.recurrent.visualizers import plots

rc = generativeaikit.recurrent

# %%
# One step is the exact solution of the flow
# ------------------------------------------

rng = np.random.default_rng(0)
k1, v1, S0 = rng.normal(size=6), rng.normal(size=3), rng.normal(size=(6, 3))
beta = 0.7
S = S0.copy()
n = 20000
for _ in range(n):
    S = S - (beta / n) * np.outer(k1, k1 @ S - v1)
lam = k1 @ k1
alpha = (1 - np.exp(-beta * lam)) / lam
assert abs(rc.efla_rate(k1[None, :], beta)[0] - alpha) < 1e-12
exact = S0 + alpha * np.outer(k1, v1 - k1 @ S0)
assert np.allclose(S, exact, atol=1e-3)

# %%
# Chunked equals recurrent
# ------------------------

T, d = 20, 8
q, k, v = rng.normal(size=(T, d)), rng.normal(size=(T, d)) * 2, rng.normal(size=(T, 4))
ref = rc.efla_recurrent(q, k, v, beta=1.0)
for chunk in (1, 3, 4, 20):
    assert np.allclose(rc.efla_chunked(q, k, v, beta=1.0, chunk=chunk).outputs, ref.outputs)
# for a short integration time the exact step and the Euler step nearly coincide
small = 1e-4
exact_small = rc.efla_recurrent(q, k, v, beta=small).outputs
euler_small = rc.delta_rule_recurrent(q, k, v, beta=small).outputs
assert np.abs(exact_small - euler_small).max() < 0.01 * np.abs(euler_small).max()

# %%
# Large keys: Euler explodes, the exact step does not
# ---------------------------------------------------
# Unnormalized keys of norm about 5.7 give :math:`\beta\lambda \approx 32` at
# :math:`\beta = 1`: far past the Euler step's stability limit of 2.

keys = rng.normal(size=(50, 8)) * 2
vals = rng.normal(size=(50, 4))
norms = {}
for b in (0.1, 1.0):
    norms[f"delta, beta = {b}"] = np.array(
        [
            np.linalg.norm(rc.delta_rule_recurrent(keys[:t], keys[:t], vals[:t], b).state)
            for t in range(1, 51)
        ]
    )
    norms[f"EFLA, beta = {b}"] = np.array(
        [
            np.linalg.norm(rc.efla_recurrent(keys[:t], keys[:t], vals[:t], b).state)
            for t in range(1, 51)
        ]
    )
print({name: f"{x[-1]:.3g}" for name, x in norms.items()})
assert norms["delta, beta = 1.0"][-1] > 1e30 and norms["EFLA, beta = 1.0"][-1] < 5

# %%
# Recall
# ------
# On unit-norm keys the exact step writes a little less than the delta rule
# (:math:`\alpha < \beta`) and recalls at least as well.

curve = rc.recall_vs_pairs((4, 8, 16, 32, 64), methods=("softmax", "delta", "efla"))
print(np.round(curve.accuracy, 2))
assert np.all(curve.of("efla") >= curve.of("delta"))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_curves(
    norms, x=np.arange(1, 51), ax=axes[0], xlabel="step", ylabel="state norm", logy=True
)
plots.plot_recall_curve(curve, ax=axes[1])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Expand :math:`\alpha` in powers of :math:`\beta` and check numerically that
# :math:`\alpha - \beta + \tfrac12\beta^2\lambda` shrinks like :math:`\beta^3`.
#
# A worked solution is in :doc:`/exercises/recurrent`.
