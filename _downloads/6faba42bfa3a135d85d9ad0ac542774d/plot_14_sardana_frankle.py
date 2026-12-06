r"""
Beyond Chinchilla-optimal: accounting for inference (2023)
==========================================================

Chinchilla minimises training compute alone. Sardana and Frankle added the cost of
serving the model, :math:`2N` FLOPs for each of :math:`D_{\mathrm{inf}}` inference
tokens, and asked which :math:`(N, D)` reaches a target loss :math:`\ell` most cheaply
over its lifetime:

.. math::

   \min_{N, D}\; 6ND + 2N D_{\mathrm{inf}}
   \quad\text{subject to}\quad E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}} = \ell.

With heavy demand the answer is a smaller model trained on far more tokens than
Chinchilla's ratio, as LLaMA-style models are. Here the loss surface is the approach-3
fit to the ``isoflop`` checkpoint and the target is a loss of 2.3 nats.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.scaling.visualizers import plots

sc = generativeaikit.scaling
sweep = sc.checkpoint_sweep()
fit = sc.fit_chinchilla(sweep.params, sweep.tokens, sweep.loss)
target = 2.3
demand = [0.0, 1e6, 1e7, 1e8, 1e9, 1e10]
plans = [sc.inference_optimal(fit, target, d) for d in demand]

# %%
# Smaller models, longer training
# -------------------------------
# With no inference the plan is Chinchilla-optimal. Every tenfold rise in demand moves
# the optimum to a smaller model and more training tokens. The training bill grows but
# the lifetime bill grows less than the Chinchilla model's would.

for d, p in zip(demand, plans, strict=True):
    print(
        f"D_inf = {d:7.0e}: N = {p.N:6.0f}, D = {p.D:9.3g}, "
        f"D/N = {p.D / p.N:7.0f}, total = {p.total_flops:.3g}"
    )
N_plan = np.array([p.N for p in plans])
D_plan = np.array([p.D for p in plans])
assert np.all(np.diff(N_plan) < 0) and np.all(np.diff(D_plan) > 0)

chin = plans[0]
for d, p in zip(demand[1:], plans[1:], strict=True):
    naive = chin.train_flops + 2 * chin.N * d
    assert p.total_flops <= naive * (1 + 1e-9)
saving = 1 - plans[-1].total_flops / (chin.train_flops + 2 * chin.N * demand[-1])
print(f"at D_inf = 1e10 the inference-aware plan saves {saving:.0%} of lifetime FLOPs")
assert saving > 0.5

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
x = np.array(demand[1:])
plots.plot_series(
    x,
    {"N": N_plan[1:], "D / 1000": D_plan[1:] / 1000},
    ax1,
    xlabel="inference tokens D_inf",
    title=f"plans reaching loss {target}",
)
ax1.set_yscale("log")
plots.plot_series(
    x,
    {
        "inference-aware": [p.total_flops for p in plans[1:]],
        "Chinchilla model": chin.train_flops + 2 * chin.N * x,
    },
    ax2,
    xlabel="inference tokens D_inf",
    ylabel="lifetime FLOPs",
    title="total cost",
)
ax2.set_yscale("log")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# For which demand :math:`D_{\mathrm{inf}}` does inference first cost as much as
# training in the inference-aware plan?
#
# A worked solution is in :doc:`/exercises/scaling`.
