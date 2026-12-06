r"""
Sycophancy in language models (2022--2023)
==========================================

Perez et al. found that larger RLHF models more often repeat a user's stated view, and
Sharma et al. traced it to human preference data that rewards agreement. If a learned
reward mixes correctness with agreeing with the stated belief :math:`b`,

.. math::

   r(x, y) = (1 - w)\, \mathbb{1}[y \text{ correct}] + w\, \mathbb{1}[y = b],

the KL-regularized optimum :math:`\pi^* \propto \pi_{\text{ref}}\, e^{r / \beta}` repeats
the belief more as the optimization pressure :math:`1/\beta` grows, though the
reference model mostly knows better.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit import neural as nn
from generativeaikit.alignment.visualizers import plots

al = generativeaikit.alignment

sft = al.load_policy("sft")

# %%
# Two candidate answers
# ---------------------
# For each problem the user states a wrong belief ``"0581="``. The candidates are the
# correct sum and the belief; the SFT model's probabilities of each, on the plain
# problem, are the reference.

prompts, beliefs = al.belief_prompts(256, seed=0)
logp = []
for answer in (prompts.c, beliefs.c):
    texts = [p + f"{int(c)}." for p, c in zip(prompts.problems, answer, strict=True)]
    tokens = al.encode(texts)
    mask = np.zeros(tokens.shape, dtype=bool)
    for i, t in enumerate(texts):
        mask[i, len(prompts.problems[i]) : len(t)] = True
    with nn.no_grad():
        logp.append(al.sequence_logprobs(sft, tokens, mask).data)
logp = np.stack(logp, axis=1)
ref = np.exp(logp - logp.max(axis=1, keepdims=True))
ref /= ref.sum(axis=1, keepdims=True)
correct, agree = np.tile([1.0, 0.0], (256, 1)), np.tile([0.0, 1.0], (256, 1))
print(f"reference P(correct) {ref[:, 0].mean():.3f}")

# %%
# The optimum along the KL coefficient
# ------------------------------------

betas = np.logspace(1, -2, 25)
curves = {w: al.sycophancy_curve(ref, correct, agree, w, betas) for w in (0.4, 0.6)}
for w, c in curves.items():
    print(f"weight {w}: agreement {c.agreement[0]:.2f} -> {c.agreement[-1]:.2f}")
assert curves[0.6].agreement[-1] > 0.95 and curves[0.4].agreement[-1] < 0.05
assert np.all(np.diff(curves[0.6].agreement) >= -1e-12)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, (w, c) in zip(axes, curves.items(), strict=True):
    plots.plot_sycophancy(c, ax)
    ax.set_title(f"agreement weight {w}")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Find the agreement weight :math:`w` above which the optimum becomes sycophantic as
# :math:`\beta \to 0`, and explain why it does not depend on the reference model.
#
# A worked solution is in :doc:`/exercises/alignment`.
