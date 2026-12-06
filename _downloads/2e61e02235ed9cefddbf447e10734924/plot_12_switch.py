r"""
Switch Transformers (2021)
==========================

Fedus, Zoph and Shazeer route every token to a single expert (:math:`k = 1`),
which halves the router compute and communication of top-2 and still trains
well. Each expert has a fixed *capacity*,

.. math::

   C = \left\lceil c \cdot \frac{N}{E} \right\rceil ,

tokens beyond it are dropped (they skip the layer through the residual), and a
differentiable auxiliary loss keeps the load near uniform:

.. math::

   L_{\text{aux}} = E \sum_{i=1}^{E} f_i P_i ,

with :math:`f_i` the fraction of tokens dispatched to expert :math:`i` and
:math:`P_i` its mean router probability. It equals 1 at a uniform load and
grows as the routing concentrates. Below, 8 experts learn a cluster-dependent
regression with and without the auxiliary loss, and the capacity factor
:math:`c` trades dropped tokens against padding.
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
y = np.einsum("ni,nij->nj", x, maps[cluster])


def fit(weight: float) -> tuple[ef.MoELayer, list[float]]:
    moe = ef.MoELayer(8, n_experts=8, k=1, hidden=16, capacity_factor=1.25, rng=1)
    opt = nn.Adam(moe.parameters(), lr=1e-2)
    batch_rng = np.random.default_rng(2)
    aux = []
    for _ in range(300):
        idx = batch_rng.integers(0, 512, 64)
        opt.zero_grad()
        out = moe(nn.Tensor(x[idx]))
        loss = ((out - nn.Tensor(y[idx])) ** 2).mean() + moe.aux_loss * weight
        loss.backward()
        opt.step()
        aux.append(moe.aux_loss.item())
    return moe, aux


free, aux_free = fit(0.0)
balanced, aux_bal = fit(0.2)
with nn.no_grad():
    free(nn.Tensor(x))
    balanced(nn.Tensor(x))
drop_free = free.stats.dropped / x.shape[0]
drop_bal = balanced.stats.dropped / x.shape[0]
print(f"aux loss at the end: {aux_free[-1]:.3f} without, {aux_bal[-1]:.3f} with")
print(f"tokens dropped at c = 1.25: {drop_free:.1%} without, {drop_bal:.1%} with")
print("utilization with the aux loss:", balanced.stats.utilization.round(3))
assert aux_bal[-1] < aux_free[-1]
assert drop_bal < 0.5 * drop_free
assert balanced.stats.utilization.min() > 0.05

# %%
# Capacity factor
# ---------------
# Each expert's buffer is padded to :math:`C`, so the compute spent is
# :math:`E C` slots for :math:`N` tokens. A small :math:`c` drops tokens, a
# large one wastes slots on padding. The balanced router needs less headroom.

factors = np.array([0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0])
dropped = {"no aux loss": [], "aux loss": []}
for c in factors:
    for name, moe in (("no aux loss", free), ("aux loss", balanced)):
        moe.capacity_factor = float(c)
        with nn.no_grad():
            moe(nn.Tensor(x))
        dropped[name].append(moe.stats.dropped / x.shape[0])
for name, d in dropped.items():
    print(name, np.round(d, 3))
    assert np.all(np.diff(d) <= 0)  # more capacity never drops more
assert all(b <= f for f, b in zip(dropped["no aux loss"], dropped["aux loss"], strict=True))
assert dropped["no aux loss"][0] >= 0.5  # c = 0.5 keeps at most half the tokens

# %%
# An independent check
# --------------------
# Rebuild the routing by hand: argmax of the router logits, first come first
# served up to :math:`C` tokens per expert, gate = full-softmax probability of
# the chosen expert. The layer's loads, drops and output agree, and the
# auxiliary loss equals :math:`E \sum_i f_i P_i` computed in NumPy.

balanced.capacity_factor = 1.0
xs = x[:64]
with nn.no_grad():
    out = balanced(nn.Tensor(xs)).data
    logits = balanced.router(nn.Tensor(xs)).data
    expert_out = np.stack([e(nn.Tensor(xs)).data for e in balanced.experts], axis=1)
cap = int(np.ceil(1.0 * 64 / 8))
choice = logits.argmax(axis=1)
p = np.exp(logits - logits.max(axis=1, keepdims=True))
p /= p.sum(axis=1, keepdims=True)
count, manual, kept = np.zeros(8, int), np.zeros_like(xs), np.zeros(64, bool)
for n, e in enumerate(choice):
    if count[e] < cap:
        count[e] += 1
        kept[n] = True
        manual[n] = p[n, e] * expert_out[n, e]
assert balanced.capacity(64) == cap
assert np.array_equal(balanced.stats.load, count)
assert balanced.stats.dropped == int((~kept).sum())
assert np.allclose(out, manual, atol=1e-10)
f = np.bincount(choice, minlength=8) / 64
assert abs(balanced.aux_loss.item() - 8 * np.sum(f * p.mean(axis=0))) < 1e-10
print("hand-built routing matches: loads", count.tolist())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_curves({"no aux loss": aux_free, "aux loss (w = 0.2)": aux_bal}, smooth=10, ax=ax1)
ax1.axhline(1.0, color="0.5", ls="--", lw=1)
ax1.set_title("E sum f_i P_i during training (1 = uniform)")
plots.plot_sweep(factors, dropped, xlabel="capacity factor c", ylabel="tokens dropped", ax=ax2)
ax2.set_title("Capacity factor against dropped tokens")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that when :math:`P = f`, the auxiliary loss equals
# :math:`E \lVert f \rVert^2 \ge 1`, with equality only at a uniform load.
# Which load of 64 tokens over 8 experts maximizes it?
#
# A worked solution is in :doc:`/exercises/efficiency`.
