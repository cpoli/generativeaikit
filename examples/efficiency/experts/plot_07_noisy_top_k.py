r"""
Sparsely-gated mixture of experts (2017)
========================================

Shazeer and colleagues make a mixture of experts *conditional*: each token runs
only the :math:`k` experts with the largest noisy router logits,

.. math::

   H(x)_i = (x W_g)_i + \epsilon_i \operatorname{softplus}((x W_{\text{noise}})_i),
   \qquad G(x) = \operatorname{softmax}(\operatorname{TopK}(H(x), k)),

so parameters grow with the number of experts :math:`E` while the compute per
token grows only with :math:`k`. Left alone, the router collapses onto a few
favourite experts (they are trained more, so they get chosen more). An
auxiliary loss on the squared coefficient of variation of the importance
:math:`\operatorname{Imp}_i = \sum_x G(x)_i` pushes the load back toward
uniform:

.. math::

   L_{\text{importance}} = w \cdot \operatorname{CV}(\operatorname{Imp})^2 .

Here 8 experts with :math:`k = 2` learn a regression whose map changes with
the token's cluster, trained with and without the balancing term.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import efficiency as ef
from generativeaikit import neural as nn
from generativeaikit.efficiency.visualizers import plots

rng = np.random.default_rng(0)
centers = rng.normal(size=(8, 8)) * 2.0
cluster = rng.integers(0, 8, 512)
x = centers[cluster] + 0.3 * rng.normal(size=(512, 8))
maps = rng.normal(size=(8, 8, 8)) / 3.0
y = np.einsum("ni,nij->nj", x, maps[cluster])  # a different linear map per cluster


def fit(weight: float) -> tuple[ef.MoELayer, list[float], float]:
    moe = ef.MoELayer(8, n_experts=8, k=2, hidden=16, noise=True, rng=1)
    opt = nn.Adam(moe.parameters(), lr=1e-2)
    batch_rng = np.random.default_rng(2)
    cvs = []
    for _ in range(300):
        idx = batch_rng.integers(0, 512, 64)
        opt.zero_grad()
        out = moe(nn.Tensor(x[idx]))
        balance = ef.importance_loss(moe.gate_values) + moe.aux_loss
        loss = ((out - nn.Tensor(y[idx])) ** 2).mean() + balance * weight
        loss.backward()
        opt.step()
        cvs.append(ef.importance_loss(moe.gate_values).item())
    moe.eval()
    with nn.no_grad():
        mse = float(np.mean((moe(nn.Tensor(x)).data - y) ** 2))
    return moe, cvs, mse


free, cv_free, mse_free = fit(0.0)
balanced, cv_bal, mse_bal = fit(0.1)
u_free, u_bal = free.stats.utilization, balanced.stats.utilization
print("utilization without balancing:", u_free.round(2))
print("utilization with balancing:   ", u_bal.round(2))
print(f"CV^2 of importance: {cv_free[-1]:.3f} -> {cv_bal[-1]:.3f}")
print(f"MSE: {mse_free:.4f} without, {mse_bal:.4f} with")
assert u_free.min() < 0.01  # an expert the router never picks
assert u_bal.min() > 0.03  # every expert takes part
assert (
    ef.importance_loss(balanced.gate_values).item()
    < 0.2 * ef.importance_loss(free.gate_values).item()
)
assert mse_bal < 1.5 * mse_free  # balancing costs little accuracy
print(f"compute per token: {balanced.k} of {len(balanced.experts)} experts")

# %%
# An independent check
# --------------------
# Recompute the layer densely in NumPy-level loops: every expert on every
# token, weighted by the router softmax renormalized over the top two logits.
# The sparse dispatch gives the same output, and the auxiliary loss equals the
# squared coefficient of variation computed by hand.

xs = nn.Tensor(x[:32])
with nn.no_grad():
    sparse = balanced(xs).data
    logits = balanced.router(xs).data
    dense = np.stack([e(xs).data for e in balanced.experts], axis=1)  # (N, E, d)
top = np.argsort(-logits, axis=1)[:, :2]
mask = np.zeros_like(logits, bool)
mask[np.arange(32)[:, None], top] = True
p = np.exp(logits - logits.max(axis=1, keepdims=True))
gates = np.where(mask, p, 0.0)
gates /= gates.sum(axis=1, keepdims=True)
assert np.allclose(sparse, np.einsum("ne,ned->nd", gates, dense), atol=1e-10)
imp = gates.sum(axis=0)
assert abs(ef.importance_loss(nn.Tensor(gates)).item() - imp.var() / imp.mean() ** 2) < 1e-10
print("sparse dispatch equals the dense top-2 mixture")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_bars(
    {f"e{i}": float(u) for i, u in enumerate(u_free)},
    baseline=1 / 8,
    ylabel="share of assignments",
    ax=ax1,
)
ax1.set_title("No balancing: the router collapses")
plots.plot_bars(
    {f"e{i}": float(u) for i, u in enumerate(u_bal)},
    baseline=1 / 8,
    ylabel="share of assignments",
    ax=ax2,
)
ax2.set_title("Importance loss: every expert is used")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Train without the balancing term and without router noise, then with noise
# only. Does noise alone keep every expert alive? Report the CV² of the
# importance in each case.
#
# A worked solution is in :doc:`/exercises/efficiency`.
