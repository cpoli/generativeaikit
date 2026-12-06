r"""
Linear scaling and warmup for large batches (Goyal et al., 2017)
================================================================

Goyal et al. trained ResNet-50 on ImageNet in one hour by growing the
minibatch to 8,192 images. Two rules made it work. The *linear scaling rule*:
multiply the batch by :math:`k`, multiply the SGD learning rate by :math:`k`.
And *gradual warmup*: the scaled rate is too large for the first steps, while
the weights are changing fast, so ramp up to it linearly,

.. math::

   \eta_t = \eta_0 + (k\eta - \eta_0)\,\frac{t}{W}, \qquad t < W.

Train the character model with SGD and momentum at batch 8, then at batch
64 for the same number of examples (eight times fewer steps): with the old
rate, with the scaled rate, and with the scaled rate after a warmup.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit import pretraining as pt
from generativeaikit.pretraining.utils import shakespeare_ids, windows

T, BASE_BATCH, BASE_LR, EXAMPLES = 32, 8, 0.1, 6400

tok, ids = shakespeare_ids("train")


def run(batch, lr, warmup=0):
    model = pt.TinyTransformer(tok.vocab_size, 32, 2, 4, T, seed=0)
    opt = nn.SGD(model.parameters(), lr=lr, momentum=0.9)
    rng = np.random.default_rng(0)
    losses = np.full(EXAMPLES // batch, np.nan)
    for step in range(len(losses)):
        opt.lr = pt.goyal_warmup(step, lr, warmup, start=BASE_LR) if warmup else lr
        opt.zero_grad()
        with np.errstate(all="ignore"):
            loss = pt.objective_loss(model, pt.causal_lm(windows(ids, T + 1, batch, rng)))
        if not np.isfinite(loss.item()):
            break
        loss.backward()
        opt.step()
        losses[step] = loss.item()
    return losses


# %%
# The rules
# ---------

k = 64 // BASE_BATCH
scaled = pt.linear_scaling(BASE_LR, 64, base_batch=BASE_BATCH)
assert abs(scaled - k * BASE_LR) < 1e-12
ramp = [pt.goyal_warmup(s, scaled, 50, start=BASE_LR) for s in (0, 25, 50)]
print("warmup: learning rate at steps 0, 25, 50:", np.round(ramp, 3))

# %%
# Four runs, 6,400 examples each
# ------------------------------

runs = {
    "batch 8, lr 0.1": run(BASE_BATCH, BASE_LR),
    "batch 64, lr 0.1": run(64, BASE_LR),
    "batch 64, lr 0.8": run(64, scaled),
    "batch 64, lr 0.8, warmup 50": run(64, scaled, warmup=50),
}
final = {name: np.nanmean(r[-10:]) if np.isfinite(r[-1]) else np.inf for name, r in runs.items()}
for name, value in final.items():
    print(f"{name:30s} final loss {value:.3f}")
assert np.isnan(runs["batch 64, lr 0.8"]).any()  # the scaled rate diverges cold
assert final["batch 64, lr 0.8, warmup 50"] < final["batch 64, lr 0.1"]
# At this tiny scale large batches still lose a little at equal examples.
assert final["batch 8, lr 0.1"] < final["batch 64, lr 0.8, warmup 50"]

fig, ax = plt.subplots(figsize=(6.5, 3.8))
for name, losses in runs.items():
    batch = BASE_BATCH if name.startswith("batch 8") else 64
    seen = (np.arange(len(losses)) + 1) * batch
    smooth = 80 if batch == BASE_BATCH else 10
    ax.plot(seen, np.convolve(losses, np.ones(smooth) / smooth, "same"), label=name)
ax.set_xlabel("training examples seen")
ax.set_ylabel("loss")
ax.set_ylim(2.2, 4.6)
ax.legend(fontsize=8)
ax.set_title("Same data, eight times fewer steps")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Find the shortest warmup that keeps the scaled run from diverging. How does
# it change when the batch is 128 and the rate 1.6?
#
# A worked solution is in :doc:`/exercises/pretraining`.
