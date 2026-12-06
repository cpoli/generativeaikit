r"""
Position interpolation (Chen et al., 2023)
==========================================

A RoPE model trained on :math:`L` tokens has only seen rotation angles
:math:`m\theta_i` for :math:`m < L`. To run it on :math:`L' > L` tokens, Chen, Wong,
Chen and Tian *interpolate* rather than extrapolate: divide every position by
:math:`s = L'/L`,

.. math::

   f'(x, m) = f\!\left(x, \frac{m}{s}\right), \qquad 0 \le \frac{m}{s} < L ,

so the long input reuses the trained range of angles at a finer spacing, then fine-tune
briefly. The paper extends LLaMA from 2k to 32k tokens in about 1000 steps, and shows
that extrapolated attention scores can blow up while interpolated ones stay bounded.

Here three RoPE models (seeds 0-2) are trained on recall with 4 pairs (10 tokens),
then run and fine-tuned on 8 pairs (18 tokens) with :math:`s = 1` (plain
extrapolation) and :math:`s = 2`. At this tiny scale the result is mixed, and the
example says so: interpolation starts from a lower mean loss, but the inputs are only
1.8 times the trained length, so extrapolation recovers faster during the fine-tune.
The paper's advantage appears at 16 times the length, where extrapolated angles are
far outside anything seen in training.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.attention import fit_task, position_model, task_batch, task_loss
from generativeaikit.attention.visualizers import plot_bars, plot_curves

# %%
# Interpolated positions stay in range
# ------------------------------------
short, long = 10, 18
for s in (1.0, 2.0):
    print(f"s = {s}: largest position {(long - 1) / s} (trained up to {short - 1})")
assert (long - 1) / 2.0 <= short - 1 < (long - 1) / 1.0

# %%
# Train short
# -----------
seeds = (0, 1, 2)
states = []
for seed in seeds:
    base = position_model("rope", "recall", seed=seed)
    fit_task(base, "recall", 4, steps=600, seed=seed)
    states.append(base.state_dict())
test = task_batch("recall", 512, 8, seed=998)

# %%
# Extend, then fine-tune
# ----------------------
names = {1.0: "s = 1 (extrapolate)", 2.0: "s = 2 (interpolate)"}
zero_shot = {n: [] for n in names.values()}
tuned = {n: [] for n in names.values()}
losses = {n: [] for n in names.values()}
for seed, state in zip(seeds, states, strict=True):
    for s, name in names.items():
        lm = position_model("rope", "recall", seed=seed)
        lm.load_state_dict(state)
        for block in lm.blocks:
            block.attn.scale = s
        zero_shot[name].append(task_loss(lm, *test).item())
        losses[name].append(fit_task(lm, "recall", 8, steps=100, seed=1).losses)
        tuned[name].append(task_loss(lm, *test).item())
mean = {n: float(np.mean(v)) for n, v in zero_shot.items()}
print("zero-shot loss per seed:", {n: np.round(v, 2).tolist() for n, v in zero_shot.items()})
print("mean zero-shot loss:", {n: round(v, 2) for n, v in mean.items()})
print("after 100 steps:", {n: np.round(v, 3).tolist() for n, v in tuned.items()})
assert mean[names[2.0]] < mean[names[1.0]]
assert max(max(v) for v in tuned.values()) < 0.1
# At 1.8x the trained length, plain extrapolation adapts faster in fine-tuning.
step20 = {n: float(np.mean([c[20] for c in v])) for n, v in losses.items()}
assert step20[names[1.0]] < step20[names[2.0]]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
plot_bars(mean, axes[0], ylabel="zero-shot loss (nats)", title="8 pairs, mean of 3 seeds")
plot_curves(
    {n: np.mean(v, axis=0) for n, v in losses.items()},
    axes[1],
    logy=True,
    title="fine-tuning on 8 pairs",
)
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Show that interpolation keeps the attention-score bound of the trained range, while
# extrapolation may not. See :doc:`/exercises/attention`.
