r"""
Weight averaging (Polyak-Ruppert 1992, SWA 2018, model soups 2022)
==================================================================

With a constant learning rate, SGD does not settle: it wanders around the
minimum at a distance set by the gradient noise. Polyak and Juditsky, and
independently Ruppert, showed that the *average* of the iterates converges at the
best possible asymptotic rate without any decay of the learning rate:

.. math::

   \bar\theta_n = \bar\theta_{n-1} + \frac{\theta_n - \bar\theta_{n-1}}{n}.

Stochastic weight averaging does the same at the end of training a network, and
a model soup averages separately fine-tuned copies of one pretrained model. Both
give one model, at the cost of running one model.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit import pretraining as pt
from generativeaikit.pretraining.systems.averaging import (
    WeightAverage,
    average_states,
    greedy_soup,
)
from generativeaikit.pretraining.utils import shakespeare_ids, windows

# %%
# A noisy quadratic
# -----------------
# The loss is :math:`\theta^2/2` and every gradient carries unit noise. The last
# iterate stalls at a mean square of :math:`\eta/(2 - \eta)`; the average falls as
# :math:`1/n`.

eta, steps = 0.3, 4000
rng = np.random.default_rng(0)
theta, total = np.full(2000, 3.0), np.zeros(2000)
last, mean = [], []
for n in range(1, steps + 1):
    theta = theta - eta * (theta + rng.normal(size=theta.shape))
    total += theta
    last.append(np.mean(theta**2))
    mean.append(np.mean((total / n) ** 2))
floor = eta / (2 - eta)
print(f"last iterate {last[-1]:.4f} (theory {floor:.4f}), average {mean[-1]:.2e} (1/n {1 / steps})")
assert np.isclose(np.mean(last[1000:]), floor, rtol=0.02)
assert np.isclose(mean[-1] * steps, 1.0, rtol=0.15)

# %%
# The end of a training run
# -------------------------

T = 32
tok, ids = shakespeare_ids("train")
_, val = shakespeare_ids("val")
test = pt.causal_lm(windows(val, T + 1, 512, np.random.default_rng(9)))
pick = pt.causal_lm(windows(val, T + 1, 512, np.random.default_rng(10)))


def build(state=None):
    model = pt.TinyTransformer(tok.vocab_size, 32, 2, 4, T, seed=0)
    if state is not None:
        model.load_state_dict({k: v.copy() for k, v in state.items()})
    return model


def loss_of(state, batch=test):
    with nn.no_grad():
        return pt.objective_loss(build(state), batch).item()


def copy_of(model):
    return {k: v.copy() for k, v in model.state_dict().items()}


model, average = build(), WeightAverage()
opt, rng = nn.AdamW(model.parameters(), lr=1e-2), np.random.default_rng(0)
seen, raw, averaged = [], [], []
for step in range(1, 2001):
    opt.zero_grad()
    pt.objective_loss(model, pt.causal_lm(windows(ids, T + 1, 16, rng))).backward()
    opt.step()
    if step > 1000:
        average.update(model)
    if step >= 200 and step % 100 == 0:
        seen.append(step)
        raw.append(loss_of(copy_of(model)))
        averaged.append(loss_of(average.state) if average.count else np.nan)
print(f"step 2000: last weights {raw[-1]:.3f}, averaged {averaged[-1]:.3f}")
assert averaged[-1] < np.mean(raw[-5:]) and averaged[-1] < raw[-1]

# %%
# A soup of fine-tuned copies
# ---------------------------
# Six copies continue from the same weights with different batches and learning
# rates. Six *separately initialized* models would not average: see the exercise.

base = copy_of(model)
cooks = []
for k, lr in enumerate([1e-3, 2e-3, 3e-3, 5e-3, 7e-3, 1e-2]):
    m = build(base)
    opt, rng = nn.AdamW(m.parameters(), lr=lr), np.random.default_rng(100 + k)
    for _ in range(300):
        opt.zero_grad()
        pt.objective_loss(m, pt.causal_lm(windows(ids, T + 1, 16, rng))).backward()
        opt.step()
    cooks.append(copy_of(m))
single = [loss_of(s) for s in cooks]
uniform = loss_of(average_states(cooks))
soup, used = greedy_soup(cooks, lambda s: -loss_of(s, pick))
greedy = loss_of(soup)
print("single models", np.round(single, 3))
print(f"uniform soup {uniform:.3f}, greedy soup {greedy:.3f} from models {used}")
assert uniform < min(single) and greedy < min(single)

fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5))
axes[0].loglog(last, label="last iterate")
axes[0].loglog(mean, label="average")
axes[0].loglog([10, steps], [1 / 10, 1 / steps], "k:", label="$1/n$")
axes[0].set(xlabel="step", ylabel="mean squared error", title="Noisy quadratic")
axes[0].legend()
axes[1].plot(seen, raw, label="last weights")
axes[1].plot(seen, averaged, label="averaged from step 1000")
axes[1].set(xlabel="step", ylabel="held-out nats per character", title="One training run")
axes[1].legend()
axes[2].plot(range(6), single, "o", color="C0", label="single models")
axes[2].plot([6.5, 8.5], [uniform, greedy], "D", color="C1", label="soups")
axes[2].set_xticks([*range(6), 6.5, 8.5], [*"123456", "uniform", "greedy"])
axes[2].set(
    xlim=(-0.7, 9.4),
    ylabel="held-out nats per character",
    title="Six fine-tuned copies",
)
axes[2].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Train two models from *different* initial weights and average them. What is the
# loss of the average, and why does a soup need a shared starting point?
#
# A worked solution is in :doc:`/exercises/pretraining`.
