r"""
Fine-tuning language models from human preferences (2019)
=========================================================

Ziegler, Stiennon, Wu, Brown, Radford, Amodei, Christiano and Irving optimized a
language model against a learned reward while penalizing its divergence from the
pretrained model :math:`\pi_{\text{ref}}`:

.. math::

   R(x, y) = r_\phi(x, y) - \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}.

The penalty keeps samples where the reward model was trained, so a high score still
means a good response. Without it the policy finds what the reward model overrates.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.alignment.visualizers import plots

al = generativeaikit.alignment

rm = al.load_reward_model()
prompts = al.addition_prompts(512, seed=11)

# %%
# Three KL coefficients
# ---------------------
# PPO against the bundled reward model, with the hidden gold reward recorded but never
# optimized. The larger :math:`\beta`, the closer the policy stays to the SFT model.

runs = {}
for beta in (0.0, 0.05, 0.3):
    runs[beta] = al.optimize_policy(
        al.load_policy("sft"), prompts, rm.score, method="ppo", steps=100, batch=16,
        group=1, max_new=32, lr=3e-4, beta=beta, gold=al.gold_reward, seed=0,
    )  # fmt: skip
    h = runs[beta]
    print(
        f"beta {beta:.2f}: proxy {h.reward[-20:].mean():.2f}, gold {h.gold[-20:].mean():.2f}, "
        f"KL {h.kl[-20:].mean():5.2f} nats"
    )
final = {b: h.gold[-20:].mean() for b, h in runs.items()}
assert runs[0.0].kl[-20:].mean() > runs[0.3].kl[-20:].mean()
assert final[0.3] > final[0.0]

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for beta, h in runs.items():
    plots.plot_rl_history(h, ("gold",), axes[0], smooth=10, label=f"beta {beta}")
    axes[1].plot(np.convolve(h.kl, np.ones(10) / 10, "valid"), label=f"beta {beta}")
axes[0].set_title("hidden reward")
axes[1].set_title("KL from the SFT model")
axes[1].set_xlabel("step")
axes[1].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Ziegler et al. also adapted :math:`\beta` to hold the KL near a target. Rerun with a
# few values of ``beta`` and plot the final gold reward against the final KL: where does
# it peak?
#
# A worked solution is in :doc:`/exercises/alignment`.
