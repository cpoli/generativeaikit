r"""
Warmup-stable-decay schedules (Hu et al., 2024)
===============================================

A cosine schedule needs the length of the run in advance: stop it early and
the learning rate is still high, continue it and there is nothing left to
decay. MiniCPM's *warmup-stable-decay* (WSD) schedule warms up, holds the
learning rate constant for as long as wanted, and cools down only at the end,

.. math::

   \eta_t = \begin{cases}
   \eta\,t/W & t < W \\
   \eta & W \le t < S \\
   \eta\,\bigl(1 - (t - S)/(T - S)\bigr) & t \ge S,
   \end{cases}

here with a linear cooldown over the last 20% of steps. The loss sits on a
plateau during the stable phase and drops sharply in the cooldown. Any
checkpoint on the plateau can be cooled down into a finished model, so one
long run gives a whole family of training budgets.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit import pretraining as pt
from generativeaikit.pretraining.utils import shakespeare_ids, windows
from generativeaikit.pretraining.visualizers import plot_curves

T, LR, STEPS, WARMUP = 32, 1e-2, 800, 50

tok, ids = shakespeare_ids("train")
_, val = shakespeare_ids("val")
held_out = pt.causal_lm(windows(val, T + 1, 256, np.random.default_rng(3)))


def train(schedule, steps, model=None, opt=None, start=0):
    if model is None:
        model = pt.TinyTransformer(tok.vocab_size, 32, 2, 4, T, seed=0)
        opt = nn.AdamW(model.parameters(), lr=LR)
    rng = np.random.default_rng(start)
    losses = []
    for step in range(start, start + steps):
        opt.lr = schedule(step)
        opt.zero_grad()
        loss = pt.objective_loss(model, pt.causal_lm(windows(ids, T + 1, 16, rng)))
        loss.backward()
        opt.step()
        losses.append(loss.item())
    with nn.no_grad():
        final = pt.objective_loss(model, held_out).item()
    return np.array(losses), final, model, opt


# %%
# Cosine against WSD at 800 steps
# -------------------------------

cosine, cos_final, *_ = train(lambda s: nn.cosine(s, LR, STEPS, warmup=WARMUP), STEPS)
schedule = lambda s: pt.wsd(s, LR, STEPS, warmup=WARMUP, decay=0.2)  # noqa: E731
wsd, wsd_final, *_ = train(schedule, STEPS)
print(f"held-out loss: cosine {cos_final:.3f}, WSD {wsd_final:.3f}")
assert wsd_final < cos_final + 0.02
cooldown = wsd[620:640].mean() - wsd[-20:].mean()
print(f"loss drop during the cooldown: {cooldown:.3f}")
assert cooldown > 0.05

# %%
# A shorter budget from the same plateau
# --------------------------------------
# Stop the stable phase at step 400 and cool down over 100 steps: a finished
# 500-step model without a separate run.

_, _, model, opt = train(lambda s: pt.wsd(s, LR, STEPS, warmup=WARMUP, decay=0.2), 400)
branch, branch_final, *_ = train(
    lambda s: LR * (1 - (s - 400) / 100), 100, model=model, opt=opt, start=400
)
print(f"500-step model cooled down from the plateau: {branch_final:.3f}")
assert branch_final < cos_final + 0.1

fig, axes = plt.subplots(2, 1, figsize=(6.5, 5.5), sharex=True, height_ratios=[1, 2])
steps = range(STEPS)
axes[0].plot(steps, [nn.cosine(s, LR, STEPS, warmup=WARMUP) for s in steps], label="cosine")
axes[0].plot(steps, [schedule(s) for s in steps], label="WSD")
axes[0].plot(np.arange(400, 500), LR * (1 - np.arange(100) / 100), label="branch at 400")
axes[0].set_ylabel("learning rate")
axes[0].legend(fontsize=8)
plot_curves({"cosine": cosine, "WSD": wsd}, ax=axes[1], smooth=20)
axes[1].plot(np.arange(400, 500), np.convolve(branch, np.ones(20) / 20, "same"), label="branch")
axes[1].legend()
axes[1].set_ylim(2.0, 3.0)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Hu et al. found an exponential cooldown works too. Replace the linear
# cooldown with :math:`\eta\,0.5^{(t - S)/\tau}` and find a :math:`\tau` that
# matches the linear one.
#
# A worked solution is in :doc:`/exercises/pretraining`.
