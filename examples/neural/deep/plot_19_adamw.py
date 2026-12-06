r"""
Decoupled weight decay (Loshchilov and Hutter 2017)
===================================================

For SGD, adding :math:`\tfrac{\lambda}{2}\|\theta\|^2` to the loss and shrinking the
weights by :math:`\eta\lambda\theta` each step are the same thing. For Adam they are not:
the L2 gradient :math:`\lambda\theta` is divided by :math:`\sqrt{\hat v_t}` like every
other gradient, so weights with large gradients are barely regularized. AdamW takes the
decay out of the adaptive step:

.. math::

    \theta_t = \theta_{t-1}
    - \eta \Big(\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda\,\theta_{t-1}\Big),

where :math:`\hat m_t` and :math:`\hat v_t` are built from the loss gradient only.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn

# %%
# A weight the loss does not use
# ------------------------------
# With L2 inside Adam, the only gradient is :math:`\lambda\theta`, which Adam normalizes
# to a step of size :math:`\eta` whatever :math:`\lambda` is. AdamW shrinks it by the
# factor :math:`1 - \eta\lambda` per step, at a rate set by :math:`\lambda`.

lr, steps = 0.01, 300
traces = {}
for name, opt_cls in (("Adam + L2", nn.Adam), ("AdamW", nn.AdamW)):
    for wd in (0.1, 1.0):
        p = nn.Tensor(np.array([1.0]), requires_grad=True)
        opt = opt_cls([p], lr=lr, weight_decay=wd)
        trace = [1.0]
        for _ in range(steps):
            opt.zero_grad()
            (p * 0.0).sum().backward()
            opt.step()
            trace.append(p.data[0])
        traces[name, wd] = np.array(trace)
        print(f"{name:9s} wd={wd}: weight after {steps} steps {trace[-1]:+.3f}")
same = traces["Adam + L2", 0.1][:50], traces["Adam + L2", 1.0][:50]
assert np.allclose(*same, atol=1e-6)  # lambda has no effect on the trajectory
assert np.allclose(traces["AdamW", 1.0], (1 - lr) ** np.arange(steps + 1))

# %%
# The weight norm of a trained network
# ------------------------------------
# The same :math:`\lambda` regularizes far more strongly through Adam's normalized
# step: weights whose loss gradients are small get L2 steps of full size :math:`\eta`.

data = datasets.spirals(400, noise=0.05, seed=0)


def batches(rng):
    idx = rng.choice(len(data.x), size=64, replace=False)
    return data.x[idx], data.labels[idx]


def loss_fn(m, batch):
    return nn.cross_entropy(m(nn.Tensor(batch[0])), batch[1])


wds = [0.0, 0.01, 0.1, 1.0]
norms = {"Adam + L2": [], "AdamW": []}
accs = {"Adam + L2": [], "AdamW": []}
for name, opt_cls in (("Adam + L2", nn.Adam), ("AdamW", nn.AdamW)):
    for wd in wds:
        model = nn.MLP([2, 32, 32, 2], activation="tanh", rng=0)
        opt = opt_cls(model.parameters(), lr=0.01, weight_decay=wd)
        nn.train(model, batches, loss_fn, opt, steps=1000, seed=0)
        with nn.no_grad():
            acc = (model(nn.Tensor(data.x)).data.argmax(1) == data.labels).mean()
        norm = np.sqrt(sum((q.data**2).sum() for q in model.parameters()))
        norms[name].append(norm)
        accs[name].append(acc)
        print(f"{name:9s} wd={wd:<5}: weight norm {norm:6.2f}, accuracy {acc:.3f}")
assert norms["AdamW"][-1] < norms["AdamW"][0]
assert accs["AdamW"][2] > 0.95 > 0.7 > accs["Adam + L2"][1]

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4))
for (name, wd), t in traces.items():
    ax0.plot(t, "-" if name == "AdamW" else "--", label=rf"{name}, $\lambda$={wd}")
ax0.axhline(0, color="k", lw=0.5)
ax0.set(xlabel="step", ylabel=r"$\theta$", title="A weight with zero loss gradient")
ax0.legend()
for name, v in norms.items():
    ax1.plot(np.array(wds) + 1e-3, v, "o-", label=name)
ax1.set(
    xscale="log",
    xlabel=r"weight decay $\lambda$ (+0.001)",
    ylabel=r"$\|\theta\|$",
    title="Two spirals, 1000 steps",
)
ax1.legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Show that for plain SGD, L2 regularization with :math:`\lambda` and decoupled decay
# with :math:`\lambda` give identical trajectories. See :doc:`/exercises/neural`.
