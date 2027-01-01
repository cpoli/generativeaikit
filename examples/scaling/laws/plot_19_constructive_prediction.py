r"""
Predicting error across scales (2019)
=====================================

Rosenfeld et al. fitted one function of model size :math:`m` and data :math:`n` to small
experiments, and used it to predict large ones:

.. math:: \epsilon(m, n) = \epsilon_0 \left| \frac{u}{u - i\eta} \right|, \qquad
          u = n^{-\alpha} + b\, m^{-\beta} + c.

Where either resource is tiny, the error is that of random guessing, :math:`\epsilon_0`.
Where both are large, it is a sum of two power laws and a constant.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

sc = generativeaikit.scaling

# %%
# Fit the small runs
# ------------------
# The checkpointed sweep holds 33 language models trained on Shakespeare. Fit only the runs
# with at most 15,000 parameters and a million tokens. Random guessing over the 84 characters
# costs :math:`\ln 84` nats.
sweep = sc.checkpoint_sweep()
small = (sweep.params <= 15_000) & (sweep.tokens <= 1_000_000)
fit = sc.fit_constructive(
    sweep.params[small], sweep.tokens[small], sweep.loss[small], e0=np.log(84)
)
print(f"fitted {small.sum()} of {len(sweep)} runs, error {100 * fit.rmse:.1f}%")
print(f"alpha = {fit.alpha:.2f} (data), beta = {fit.beta:.2f} (size)")

# %%
# Predict the large ones
# ----------------------
# The other runs have up to 7 times the parameters and 10 times the tokens.
predicted = fit.predict(sweep.params, sweep.tokens)
error = np.abs(predicted / sweep.loss - 1)[~small]
print(f"{error.size} larger runs predicted")
print(f"mean error {100 * error.mean():.1f}%, worst {100 * error.max():.1f}%")
assert small.sum() == 11
assert error.mean() < 0.04
assert error.max() < 0.11

# %%
# The landscape and its predictions
# ---------------------------------
fig, axes = plt.subplots(1, 2, figsize=(9.8, 4))
m, n = np.meshgrid(np.geomspace(300, 2e5, 60), np.geomspace(5e3, 2e7, 60))
contours = axes[0].contourf(m, n, fit.predict(m, n), levels=12, cmap="viridis")
fig.colorbar(contours, ax=axes[0], label="predicted loss (nats)")
axes[0].plot(sweep.params[small], sweep.tokens[small], "wo", mec="k", label="fitted")
axes[0].plot(sweep.params[~small], sweep.tokens[~small], "r^", mec="k", label="predicted")
axes[0].set(xscale="log", yscale="log", xlabel="parameters", ylabel="tokens", title="Landscape")
axes[0].legend(loc="upper right")
axes[1].plot(sweep.loss[small], predicted[small], "o", color="0.6", mec="k", label="fitted")
axes[1].plot(sweep.loss[~small], predicted[~small], "r^", mec="k", label="predicted")
ends = [sweep.loss.min(), sweep.loss.max()]
axes[1].plot(ends, ends, "k--", lw=1)
axes[1].set(xlabel="measured loss", ylabel="loss from the fit", title="Extrapolation")
axes[1].legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Fit all 33 runs. For a model with 10,000 parameters trained on a million tokens, which
# lowers the predicted loss more: twice the parameters or twice the tokens?
#
# A worked solution is in :doc:`/exercises/scaling`.
