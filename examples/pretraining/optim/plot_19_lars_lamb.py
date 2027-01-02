r"""
Layer-wise rates for large batches: LARS and LAMB (You et al., 2017 and 2019)
=============================================================================

Spreading a batch over more machines shortens training only if the number of
steps falls too, so each step has to go further. Raising the learning rate works
up to a point: the ratio of a layer's weights to its gradient differs from layer
to layer, and the layer with the smallest ratio diverges first. LARS gives every
layer a step proportional to the size of its own weights,

.. math::

   \Delta w_\ell = -\eta\,\kappa\,
   \frac{\lVert w_\ell \rVert}{\lVert g_\ell \rVert}\, g_\ell,

and LAMB does the same with Adam's direction in place of the gradient
:math:`g_\ell`. LAMB trained BERT in 76 minutes with a batch of 32,768.

Read the same 6400 windows of Shakespeare in batches of 8 and of 128, and compare
four optimizers on the large batch, which leaves only 50 steps.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit import pretraining as pt
from generativeaikit.pretraining.utils import shakespeare_ids, windows

EXAMPLES, T, WARMUP = 6400, 32, 10
tok, ids = shakespeare_ids("train")


def model():
    return pt.TinyTransformer(tok.vocab_size, 32, 2, 4, T, seed=0)


# %%
# Why one rate does not fit all layers
# ------------------------------------

net = model()
pt.objective_loss(net, pt.causal_lm(windows(ids, T + 1, 128, np.random.default_rng(0)))).backward()
ratio = np.sort(
    [np.linalg.norm(p.data) / np.linalg.norm(p.grad) for p in net.parameters() if p.data.any()]
)
print(f"|w| / |g| runs from {ratio[0]:.1f} to {ratio[-1]:.0f} across {len(ratio)} tensors")

# %%
# Train at equal numbers of examples
# ----------------------------------
# Each large-batch optimizer runs at the best rate of a small search.


def train(batch, optimizer, warmup=WARMUP):
    m = model()
    opt = optimizer(m.parameters())
    lr, rng, losses = opt.lr, np.random.default_rng(0), []
    for step in range(EXAMPLES // batch):
        opt.lr = lr * min(1, (step + 1) / warmup)
        loss = pt.objective_loss(m, pt.causal_lm(windows(ids, T + 1, batch, rng)))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return np.array(losses)


curves = {
    "SGD, batch 8": train(8, lambda p: nn.SGD(p, lr=0.1, momentum=0.9), warmup=1),
    "SGD": train(128, lambda p: nn.SGD(p, lr=0.4, momentum=0.9)),
    "AdamW": train(128, lambda p: nn.AdamW(p, lr=0.03)),
    "LARS": train(128, lambda p: pt.LARS(p, lr=10)),
    "LAMB": train(128, lambda p: pt.LAMB(p, lr=0.06)),
}
final = {name: curve[-len(curve) // 10 :].mean() for name, curve in curves.items()}
for name, loss in final.items():
    print(f"{name:13s} {len(curves[name]):4d} steps  final loss {loss:.3f}")

# The layer-wise optimizers get further in 50 steps, but 800 small steps get further still.
assert max(final["LARS"], final["LAMB"]) < min(final["SGD"], final["AdamW"]) - 0.05
assert final["SGD, batch 8"] < min(final["LARS"], final["LAMB"]) - 0.2
assert ratio[-1] > 10 * ratio[0]

fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.5, 3.6), width_ratios=(1, 1.6))
ax.semilogy(ratio, "o", color="C0", ms=4)
ax.set(xlabel="weight tensor, sorted", ylabel=r"$\|w\| / \|g\|$ at the start")
for (name, curve), color in zip(curves.items(), ("0.6", "C1", "C3", "C2", "C0"), strict=True):
    seen = np.arange(1, len(curve) + 1) * (EXAMPLES / len(curve))
    smooth = curve if len(curve) < 100 else np.convolve(curve, np.ones(16) / 16, "valid")
    label = name if "," in name else f"{name}, batch 128"
    bx.plot(seen[-len(smooth) :], smooth, color=color, label=label)
bx.set(xlabel="training windows read", ylabel="training loss (nats)", ylim=(2.2, 4.6))
bx.legend(fontsize=8)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The point of LARS is that the size of the gradient no longer matters. Multiply
# the loss by 100 and take one step with SGD and with LARS. How much does each
# layer move, relative to its weights?
#
# A worked solution is in :doc:`/exercises/pretraining`.
