r"""
RMSNorm: normalization without the mean (Zhang and Sennrich, 2019)
==================================================================

Layer norm subtracts the mean and divides by the standard deviation. Zhang and Sennrich
argued that only the rescaling matters, and dropped the mean and the bias:

.. math::

   \operatorname{RMSNorm}(x)_i = \frac{x_i}{\operatorname{RMS}(x)}\, g_i , \qquad
   \operatorname{RMS}(x) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2} .

It keeps layer norm's invariance to the *scale* of the input and gives up invariance to a
*shift*. The paper reports the same quality in 7 to 64% less running time; Llama and most
open models since have used it.

Here both norms are checked for the two invariances, then train the same transformer.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.attention import TransformerLM, fit_task, task_accuracy, task_batch
from generativeaikit.attention.visualizers import plot_curves

# %%
# Scale and shift
# ---------------
# How far the normalized vector moves when the input is multiplied by 10, and when 3 is
# added to every entry.
x = np.random.default_rng(0).normal(size=(1, 64))


def layer(a):
    return (a - a.mean()) / a.std()


def rms(a):
    return nn.rms_norm(nn.Tensor(a), eps=1e-12).data


change = {
    name: [float(np.abs(norm(y) - norm(x)).max()) for y in (10 * x, x + 3)]
    for name, norm in (("layer norm", layer), ("RMSNorm", rms))
}
print("largest change (scale, shift):", {k: np.round(v, 6) for k, v in change.items()})
assert np.allclose(change["layer norm"], 0.0, atol=1e-9)
assert np.isclose(change["RMSNorm"][0], 0.0, atol=1e-9)
assert change["RMSNorm"][1] > 0.5

# %%
# The same transformer with either norm
# -------------------------------------
# A 2-layer model has five norms of width 32. RMSNorm drops five bias vectors,
# :math:`5 \times 32 = 160` parameters, and learns the copy task just as well.
# Each norm is trained from two random starts, because the start matters more than the norm:
# RMSNorm is late from seed 0 and level with layer norm from seed 1.
tokens, mask = task_batch("copy", 300, 8, seed=99)
losses, accuracy, size = {}, {}, {}
for norm in ("layer", "rms"):
    for seed in (0, 1):
        model = TransformerLM(18, 32, 2, 4, 64, seed=seed, norm=norm)
        size[norm] = sum(p.data.size for p in model.parameters())
        losses[norm, seed] = np.asarray(fit_task(model, "copy", 8, steps=400, seed=seed).losses)
        accuracy[norm, seed] = task_accuracy(model, tokens, mask)
print("parameters:", size, " copy accuracy:", {k: round(a, 3) for k, a in accuracy.items()})
assert size["layer"] - size["rms"] == 160
assert min(accuracy.values()) > 0.98

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
where = np.arange(2)
for shift, (name, values) in zip((-0.2, 0.2), change.items(), strict=True):
    axes[0].bar(where + shift, values, 0.38, label=name)
axes[0].set_xticks(where, ["input x 10", "input + 3"])
axes[0].set_ylabel("largest change of the output")
axes[0].legend(frameon=False)
axes[0].set_title("RMSNorm is not shift-invariant")
plot_curves(
    {
        f"{label}, seed {seed}": losses[norm, seed]
        for norm, label in (("layer", "layer norm"), ("rms", "RMSNorm"))
        for seed in (0, 1)
    },
    axes[1],
    logy=True,
    title="copy task: both norms learn it",
)
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Show that layer norm is RMSNorm applied to the centred vector. See
# :doc:`/exercises/attention`.
