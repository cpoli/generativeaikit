r"""
Cosine annealing with warm restarts (SGDR, 2016)
================================================

Loshchilov and Hutter annealed the learning rate along half a cosine and then
*restarted* it at the top, with each cycle :math:`T_\text{mult}` times longer
than the last:

.. math::

   \eta_t = \eta_{\min} + \tfrac12(\eta_{\max} - \eta_{\min})
   \bigl(1 + \cos(\pi\,T_\text{cur}/T_i)\bigr).

The end of every cycle is a low-learning-rate snapshot, a usable model, so a
run has good *anytime* performance instead of one good model at the end. The
cosine shape (without restarts) is still the default schedule for language
model pretraining.

Train the same character model on Shakespeare with a constant learning rate
and with SGDR (cycles of 100, 200 and 400 steps), with batches of 4 windows,
and compare held-out loss at the end of each cycle.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit import pretraining as pt
from generativeaikit.pretraining.utils import shakespeare_ids, windows
from generativeaikit.pretraining.visualizers import plot_curves

T, LR, STEPS, BATCH = 32, 1e-2, 700, 4
ends = [99, 299, 699]  # the last step of each cycle

tok, ids = shakespeare_ids("train")
_, val = shakespeare_ids("val")
held_out = pt.causal_lm(windows(val, T + 1, 256, np.random.default_rng(3)))


def run(schedule):
    model = pt.TinyTransformer(tok.vocab_size, 32, 2, 4, T, seed=0)
    opt = nn.AdamW(model.parameters(), lr=LR)
    rng = np.random.default_rng(0)
    losses, snapshots = [], []
    for step in range(STEPS):
        opt.lr = schedule(step)
        opt.zero_grad()
        loss = pt.objective_loss(model, pt.causal_lm(windows(ids, T + 1, BATCH, rng)))
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if step in ends:
            with nn.no_grad():
                snapshots.append(pt.objective_loss(model, held_out).item())
    return np.array(losses), np.array(snapshots)


# %%
# The schedule
# ------------

lrs = np.array([pt.sgdr(s, LR, 100, mult=2) for s in range(STEPS)])
restarts = np.flatnonzero(np.diff(lrs) > 0) + 1
print("restarts at steps", restarts.tolist())
assert restarts.tolist() == [100, 300]

# %%
# Two runs, same batches
# ----------------------

constant, constant_snaps = run(lambda s: LR)
restarted, sgdr_snaps = run(lambda s: pt.sgdr(s, LR, 100, mult=2))
print("held-out loss at cycle ends, constant:", constant_snaps.round(3))
print("held-out loss at cycle ends, SGDR:    ", sgdr_snaps.round(3))
# The first cycle is too short to pay for its cooldown; the later ones win.
assert np.all(sgdr_snaps[1:] < constant_snaps[1:])
# A restart costs loss for a while: just after the jump the loss rises.
assert restarted[310:330].mean() > restarted[280:300].mean()

fig, axes = plt.subplots(2, 1, figsize=(6.5, 5.5), sharex=True, height_ratios=[1, 2])
axes[0].plot(lrs, color="C1")
axes[0].set_ylabel("learning rate")
plot_curves({"constant": constant, "SGDR": restarted}, ax=axes[1], smooth=20)
axes[1].plot(ends, sgdr_snaps, "k*", ms=10, label="SGDR snapshots (held out)")
axes[1].plot(ends, constant_snaps, "kx", ms=8, label="constant (held out)")
axes[1].legend()
axes[1].set_ylim(2.0, 3.2)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Average the predictions of the three SGDR snapshots (Huang et al.'s
# "snapshot ensembles"). Is the ensemble's held-out loss below the last
# snapshot's?
#
# A worked solution is in :doc:`/exercises/pretraining`.
