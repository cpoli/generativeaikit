r"""
Masked diffusion language models: LLaDA (2025)
==============================================

Nie, Zhu, You and colleagues trained an 8B-parameter language model with no left-to-right
factorization. A time :math:`t \sim U(0, 1)` masks each token independently with
probability :math:`t`; a bidirectional transformer, with no time input, predicts the
masked tokens, and the loss bounds the negative log-likelihood:

.. math::

   -\log p_\theta(x_0) \le -\mathbb E_{t, x_t}\Big[\frac 1t \sum_{i}
   \mathbf 1[x_t^i = \mathrm M]\, \log p_\theta(x_0^i \mid x_t)\Big].

Sampling starts from a fully masked response, predicts every mask, then re-masks a
shrinking number of them. Re-masking the *least confident* predictions, rather than a
random subset, lets the easy tokens settle first and conditions the hard ones on them.
Here the model is a two-layer transformer on Dyck strings from the ``llada`` checkpoint.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.diffusion.visualizers import plots

df, nn = generativeaikit.diffusion, generativeaikit.neural
data = generativeaikit.datasets.dyck(2000, 2, 12, seed=1).tokens
net = df.TokenDenoiser(5, 4, length=12, d=32, layers=2, heads=4, timed=False, rng=0)
net.load_state_dict(df.checkpoint_state("llada"))
logits = df.model_logits(net)

# %%
# A likelihood bound
# ------------------
# On held-out strings the bound is far below the 12 log 4 nats of a uniform model; the
# exact entropy of the uniform distribution over the 132 x 64 valid strings is lower
# still.

with nn.no_grad():
    bound = (
        np.mean([df.masked_loss(net, data, 4, np.random.default_rng(k)).item() for k in range(5)])
        * 12
    )
print(
    f"{net.num_parameters()} parameters; NLL bound {bound:.2f} nats per string, "
    f"uniform {12 * np.log(4):.2f}, exact entropy {np.log(132 * 64):.2f}"
)
assert np.log(132 * 64) < bound < 12 * np.log(4)

# %%
# Low-confidence against random re-masking
# ----------------------------------------
# The same model and the same number of steps; only the re-masking rule changes.
# Predictions are sampled at temperature 1: greedy prediction from an all-mask start is
# deterministic, so it would return one string 500 times.

steps = [1, 2, 3, 4, 6, 12]
valid, distinct = {}, {}
for rule in ("low_confidence", "random"):
    out = [
        df.llada_sample(
            logits,
            np.zeros((500, 0), np.int64),
            12,
            4,
            k,
            np.random.default_rng(0),
            remasking=rule,
            temperature=1.0,
        )
        for k in steps
    ]
    valid[rule] = [float(df.dyck_valid(o).mean()) for o in out]
    distinct[rule] = len({tuple(row) for row in out[-1]})
    print(
        f"{rule:>14}: valid",
        dict(zip(steps, np.round(valid[rule], 3).tolist(), strict=False)),
        f"distinct at 12 steps {distinct[rule]}",
    )
assert all(a > b for a, b in zip(valid["low_confidence"][2:], valid["random"][2:], strict=False))
assert valid["low_confidence"][-1] > 0.7 and distinct["low_confidence"] > 300

# %%
# Completing a prompt
# -------------------
# The first four tokens are given and never masked; the model fills in the rest.

prompt = data[:200, :4]
done = df.llada_sample(logits, prompt, 8, 4, 8, np.random.default_rng(0))
print(f"valid completions of data prefixes: {df.dyck_valid(done).mean():.3f}")
assert (done[:, :4] == prompt).all() and df.dyck_valid(done).mean() > 0.8

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for rule, v in valid.items():
    plots.plot_curve(np.array(v), axes[0], x=np.array(steps), label=rule)
axes[0].set_xlabel("sampling steps")
axes[0].set_ylabel("valid fraction")
plots.plot_tokens(done[:20], axes[1])
axes[1].axvline(3.5, color="w")
axes[1].set_title("prompt (left of the line) and completion")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Go back to greedy predictions (``temperature=0.0``). Low-confidence re-masking then
# returns a single string; random re-masking still returns hundreds. Where does the
# randomness come from, and is it a good source of diversity?
#
# A worked solution is in :doc:`/exercises/diffusion`.
