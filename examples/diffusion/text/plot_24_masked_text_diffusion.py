r"""
Masked and score-entropy text diffusion (2023-2024)
===================================================

Text has no gradient, so what replaces the score? SEDD learns the *ratios*
:math:`s(x)_y \approx p_t(y)/p_t(x)` between sequences that differ in one token, with a
loss that keeps them positive:

.. math:: \sum_y w_y \left( s_y - r_y - r_y \log \frac{s_y}{r_y} \right), \qquad
    r_y = \frac{p_t(y)}{p_t(x)}.

MDLM showed that when the noise only masks tokens, everything simplifies: the ratios are
the probabilities of the masked token times a known factor, and the bound on the
likelihood is a weighted average of the masked-language-model loss of BERT. Together they
closed much of the gap with autoregressive models and led to large ones such as LLaDA.
"""

# %%
from itertools import product

import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

df, nn = generativeaikit.diffusion, generativeaikit.neural
MASK = 2
every = np.array(list(product((0, 1), repeat=8)))
dyck = every[df.dyck_valid(every)]
logits = df.exact_logits(dyck, np.ones(len(dyck)) / len(dyck), vocab=3, mask_id=MASK)
print(len(dyck), "balanced strings of length 8")

# %%
# A cross-entropy that is a likelihood
# ------------------------------------
# The data are the 14 balanced strings of four pairs of brackets, all equally likely, and
# the denoiser is exact. The masked loss, summed over the tokens, must then equal
# :math:`-\log p(x) = \log 14` for every string.

x = np.repeat(dyck, 300, axis=0)


def model(tokens, *_):
    return nn.Tensor(logits(tokens))


runs = [df.masked_loss(model, x, MASK, np.random.default_rng(i)).data * 8 for i in range(40)]
print(f"masked loss {np.mean(runs):.3f}, log 14 = {np.log(14):.3f}")
assert np.isclose(np.mean(runs), np.log(14), rtol=1e-6, atol=0.03)

# %%
# The score entropy is the same loss
# ----------------------------------
# At a masked position, the ratios are :math:`(1-t)/t` times the token probabilities.
# Given the true token, the score entropy differs from the cross-entropy
# :math:`-\log p(x_i)` by the same factor and a term that does not depend on the model.

t, p = 0.3, np.array([[0.7, 0.3], [0.2, 0.8], [0.5, 0.5]])
truth = np.eye(2)[[0, 0, 1]]  # the tokens under the masks
target = df.absorbing_ratios(truth, t)
entropy = df.score_entropy(df.absorbing_ratios(p, t), target)
cross_entropy = -np.log((p * truth).sum(1))
print("score entropy ", entropy.round(3), " (1-t)/t * CE", ((1 - t) / t * cross_entropy).round(3))
assert np.allclose(entropy, (1 - t) / t * cross_entropy, rtol=1e-6)

# %%
# Sampling by unmasking
# ---------------------
# Generation starts from masks only and reveals tokens at random. Tokens revealed in the
# same step do not see each other, so a few steps break the brackets even with a perfect
# model.

steps = [1, 2, 4, 8, 16, 32, 64]
rng = np.random.default_rng(0)
valid = [float(df.dyck_valid(df.mdlm_sample(logits, 4000, 8, MASK, n, rng)).mean()) for n in steps]
print("balanced:", {n: f"{v:.0%}" for n, v in zip(steps, valid, strict=True)})
assert valid[0] < 0.35 and valid[-1] > 0.95 and all(np.diff(valid) > 0)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].hist(np.array(runs), bins=12, color="C0", alpha=0.7)
axes[0].axvline(np.log(14), color="C3", ls="--", label="log 14")
axes[0].set(xlabel="masked loss, nats per string", ylabel="runs", title="Loss of the exact model")
axes[0].legend()
axes[1].semilogx(steps, valid, "o-", base=2)
axes[1].set(xlabel="sampling steps", ylabel="balanced strings", ylim=(0, 1.05))
axes[1].set_title("Unmasking in parallel has a price")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# With one step, every position is drawn from its own marginal. Compute from ``dyck`` the
# probability that the result is balanced, and compare it with the sampler.
#
# A worked solution is in :doc:`/exercises/diffusion`.
