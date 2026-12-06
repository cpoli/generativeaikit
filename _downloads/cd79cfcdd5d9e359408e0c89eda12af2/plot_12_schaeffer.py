r"""
Are emergent abilities of large language models a mirage? (2023)
=================================================================

Schaeffer, Miranda and Koyejo argued that many emergent abilities come from the
metric, not the model. If a model gets each of :math:`L` answer tokens right with
probability :math:`p(N)` that improves smoothly with size, exact match behaves like

.. math::

   \text{exact match} \approx p(N)^{L},

which sits near zero until :math:`p` is close to one and then shoots up. Scored by a
continuous metric, per-token accuracy or the answer's log-likelihood, the *same*
models improve gradually and already beat chance where exact match looks flat. We
re-score the six addition models of the previous example, from the ``emergence``
checkpoint.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.scaling.visualizers import plots

sc = generativeaikit.scaling
t = sc.checkpoint_table("emergence")
N = t["params"]
scores = [
    sc.AnswerScores(p, c, t["mask"]) for p, c in zip(t["prob"], t["correct_token"], strict=True)
]
em = np.array([sc.exact_match(s) for s in scores])
tok = np.array([sc.token_accuracy(s) for s in scores])
ll = np.array([np.mean(sc.token_log_likelihood(s)) for s in scores])
length = float(np.mean(t["mask"].sum(axis=1)))


def sharpness(y: np.ndarray) -> float:
    """Share of the total change made in the single largest step between sizes."""
    return float(np.max(np.abs(np.diff(y))) / abs(y[-1] - y[0]))


# %%
# Same models, three metrics
# --------------------------
# The smallest model already gets half its answer tokens right, five times the 10 %
# of guessing a digit, while its exact match is under 3 %. The continuous metrics move
# less of their range in the one big step. Raising per-token accuracy to the mean
# answer length, :math:`p^L`, brings the jump back: the sharpness is made by the metric.
# (Its values overshoot exact match for small models, whose errors are not independent
# across tokens.)

print(f"mean answer length L = {length:.2f} tokens")
for n, e, a, lik in zip(N, em, tok, ll, strict=True):
    print(
        f"N = {n:>6.0f}: exact {e:.3f}, per-token {a:.3f} (p^L = {a**length:.3f}), "
        f"log-likelihood {lik:.3f}"
    )
s = {
    "exact match": sharpness(em),
    "per-token": sharpness(tok),
    "p^L": sharpness(tok**length),
    "log-lik": sharpness(ll),
}
print("share of the change in the largest step: " + ", ".join(f"{k} {v:.2f}" for k, v in s.items()))
assert em[0] < 0.05 and tok[0] > 5 * 0.1
assert s["exact match"] > s["per-token"] and s["exact match"] > s["log-lik"]
assert np.all(np.diff(tok) > 0) and np.all(np.diff(ll) > 0)
assert sharpness(tok**length) > 1.2 * sharpness(tok)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
plots.plot_series(
    N,
    {"exact match": em, "per-token accuracy": tok, "per-token accuracy ^ L": tok**length},
    axes[0],
    xlabel="non-embedding parameters N",
    ylabel="accuracy",
    title="nonlinear vs linear metric",
)
plots.plot_series(
    N,
    {"mean answer log-likelihood": ll},
    axes[1],
    xlabel="non-embedding parameters N",
    ylabel="nats",
    title="continuous metric",
)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Schaeffer et al. also showed that *too few test problems* can manufacture a jump.
# Resample 30 of the 300 problems many times and report how often exact match of the
# 3792-parameter model is exactly zero. What about per-token accuracy?
#
# A worked solution is in :doc:`/exercises/scaling`.
