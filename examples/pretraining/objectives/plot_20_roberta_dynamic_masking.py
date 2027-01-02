r"""
RoBERTa: a better recipe for the same model (Liu et al., 2019)
==============================================================

RoBERTa kept BERT's architecture and masked-LM loss and changed the training:
more data, larger batches, more steps, no next-sentence task, and masks that are
drawn afresh. BERT's masks were drawn once, in preprocessing, with ten copies of
the data to add variety. With *dynamic* masking, window :math:`x` gets a new mask
:math:`m_t` every time it is read,

.. math::

   \mathcal{L} = \mathbb{E}_{x}\,\mathbb{E}_{m_t}
   \Bigl[-\sum_{i \in m_t} \log p_\theta(x_i \mid x_{\setminus m_t})\Bigr],

so each pass over the data is a different exercise. In the paper this last change
was worth little next to ten fixed copies, and was kept because it is simpler.

Train the same small encoder on 512 windows with one fixed mask each, with ten
fixed masks, and with dynamic masks.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit import pretraining as pt
from generativeaikit.pretraining.utils import shakespeare_ids, windows

T, POOL, STEPS, EVERY = 32, 512, 800, 50

tok, ids = shakespeare_ids("train")
_, val = shakespeare_ids("val")
specials = pt.special_tokens(tok.vocab_size)
pool = windows(ids, T, POOL, np.random.default_rng(2))
held_out = pt.mask_tokens(windows(val, T, 256, np.random.default_rng(1)), specials, seed=5)

# %%
# Fixed and dynamic masks
# -----------------------


def train(copies):
    """Loss on the training batch and on held-out text; ``copies=None`` masks dynamically."""
    fixed = [pt.mask_tokens(pool, specials, seed=3 + k) for k in range(copies or 0)]
    model = pt.TinyTransformer(specials.size, 32, 2, 4, T, causal=False, seed=0)
    opt, rng = nn.AdamW(model.parameters(), lr=5e-3), np.random.default_rng(0)
    losses, held = [], []
    for step in range(1, STEPS + 1):
        rows = rng.integers(0, POOL, 32)
        if copies is None:
            batch = pt.mask_tokens(pool[rows], specials, seed=rng)
        else:
            copy = fixed[rng.integers(copies)]
            batch = pt.ObjectiveBatch(copy.inputs[rows], copy.targets[rows])
        loss = pt.objective_loss(model, batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if step % EVERY == 0:
            with nn.no_grad():
                held.append(pt.objective_loss(model, held_out).item())
    return np.reshape(losses, (-1, EVERY)).mean(1), np.array(held)


runs = {
    "one fixed mask": train(1),
    "ten fixed masks": train(10),
    "dynamic masks": train(None),
}
for name, (loss, held) in runs.items():
    print(f"{name:16s} training loss {loss[-1]:.2f}  held-out loss {held[-1]:.2f}")

# One fixed mask is memorized. Ten copies already prevent most of that, as in the paper.
final = {name: held[-1] for name, (_, held) in runs.items()}
assert runs["one fixed mask"][0][-1] < 1 and final["one fixed mask"] > 5
assert final["dynamic masks"] < 3
assert abs(final["ten fixed masks"] - final["dynamic masks"]) < 0.4

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharex=True, sharey=True)
steps = np.arange(EVERY, STEPS + 1, EVERY)
for k, title in enumerate(("training batches", "held-out text")):
    for (name, curves), color in zip(runs.items(), ("C3", "C1", "C0"), strict=True):
        axes[k].plot(steps, curves[k], color=color, label=name)
    axes[k].set(title=title, xlabel="step")
axes[0].set_ylabel("masked-LM loss (nats)")
axes[1].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# After how many readings of a window has every character been masked at least
# once with probability 1/2, if 15% are masked each time and the window has 32
# characters? What fraction is never a target with one fixed mask?
#
# A worked solution is in :doc:`/exercises/pretraining`.
