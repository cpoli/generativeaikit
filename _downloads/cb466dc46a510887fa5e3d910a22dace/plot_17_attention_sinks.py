r"""
Attention sinks (Xiao et al., 2023)
===================================

A model served on an endless stream must bound its key-value cache. The obvious bound,
a sliding window of the last :math:`w` tokens, fails as soon as the first token leaves
the window. Xiao and colleagues found why: softmax weights sum to one, so a head with
nothing to read parks its mass on a token every query can see, the first. Evicting
that *sink* moves the parked mass onto real tokens. Keeping the first few keys beside
the window (StreamingLLM) restores the model:

.. math::

   \text{visible}(i) = \{\, j \le i : i - j < w \ \text{or}\ j < s \,\}.

Here a 4-layer character model (85k parameters, trained for 3000 steps and loaded from
a checkpoint built by ``scripts/checkpoints/attention.py``) learned Shakespeare with a
fixed start token opening every window, as the paper's pre-training with a dedicated
sink token does. It is evaluated with a window of 8 keys, with and without that token.
At this size the sink is weak, so keeping it recovers only part of the loss the window
costs; the paper's billion-parameter models park far more mass on token 0 and
recover nearly all of it.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit.attention import sink_mass, sink_model, streaming_mask, with_start
from generativeaikit.attention.visualizers import plot_curves, plot_mask, plot_sink_mass

# %%
# The checkpoint
# --------------
lm = sink_model()
print("parameters:", lm.num_parameters())
T, start = lm.context, lm.vocab - 1
tok = datasets.CharTokenizer.from_text(datasets.shakespeare("train") + datasets.shakespeare("val"))
held_out = next(datasets.batches(np.asarray(tok.encode(datasets.shakespeare("val"))), T, 128, 7))
x, y = with_start(held_out.x, start)

# %%
# Mass on the first token
# -----------------------
# A query at position :math:`i` attending uniformly gives token 0 a weight of
# :math:`1/(i+1)`. A sink head gives it far more, although the start token carries no
# information about the next character.
profile = sink_mass(lm, x, start=8)
print("mass on token 0:", np.round(profile.mass, 3).tolist())
print(f"uniform: {profile.uniform:.3f}")
assert profile.mass.max() > 2 * profile.uniform

# %%
# Streaming with and without the sink
# -----------------------------------
w = 8


def loss_by_position(mask):
    """Mean next-character loss at every position, under an attention mask."""
    with nn.no_grad():
        logits = lm(x, mask).data
    top = logits.max(-1, keepdims=True)
    log_z = np.log(np.exp(logits - top).sum(-1)) + top[..., 0]
    return (log_z - np.take_along_axis(logits, y[..., None], -1)[..., 0]).mean(0)


masks = {
    "dense": None,
    f"window {w}": streaming_mask(T, w),
    f"window {w} + sink": streaming_mask(T, w, sinks=1),
}
curves = {name: loss_by_position(m) for name, m in masks.items()}
beyond = {name: float(c[w:].mean()) for name, c in curves.items()}
print("loss beyond the window:", {k: round(v, 3) for k, v in beyond.items()})
dense, window, sink = beyond.values()
print(f"recovered by the sink: {(window - sink) / (window - dense):.0%}")
assert window > sink > dense

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
plot_sink_mass(profile, axes[0])
axes[0].tick_params(axis="x", rotation=90)
plot_mask(masks[f"window {w} + sink"][:16, :16], axes[1], title=f"window {w} + sink")
plot_curves(curves, axes[2], xlabel="position", ylabel="loss", title="loss per position")
axes[2].axvline(w, color="grey", linestyle=":")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# With window :math:`w` and :math:`s` sinks over a stream of length :math:`n`, how many
# query-key pairs are scored? Compare with dense attention.
# See :doc:`/exercises/attention`.
