r"""
Distilling the knowledge in a neural network (2015)
===================================================

Hinton, Vinyals and Dean train a small student on the teacher's *soft targets*,
the softmax of its logits :math:`v` at a raised temperature :math:`T`. The
relative sizes of the wrong-class probabilities ("a 2 looks more like a 3 than
a 7") are the *dark knowledge* that hard labels throw away. The loss is

.. math::

   C = \alpha\, T^2\, \mathrm{KL}\big(p_T \,\Vert\, q_T\big)
       + (1 - \alpha)\, \mathrm{CE}(q_1, y),
   \qquad
   \frac{\partial C}{\partial z_i} = \alpha\, T\, (q_{T,i} - p_{T,i}) + \dots,

where the :math:`T^2` keeps the soft-target gradient on the scale of the hard
one. As :math:`T \to \infty` the gradient tends to :math:`(z_i - v_i)/K`:
distillation becomes logit matching.

The paper's sharpest experiment removes a digit from the transfer set. Here a
teacher MLP learns noisy seven-segment digits; a 32-unit student then learns
from the teacher's soft targets on a transfer set **with every 3 removed**.
The student never sees a 3, yet the soft targets on the other digits teach it
what a 3 is.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import efficiency as ef
from generativeaikit import neural as nn
from generativeaikit.efficiency.visualizers import plots


def noisy(d: datasets.DigitImages, seed: int) -> np.ndarray:
    x = d.images.reshape(len(d.labels), -1)
    return np.abs(x - (np.random.default_rng(seed).random(x.shape) < 0.03))


train_set, val_set, test_set = (
    datasets.digits(n, seed=s) for n, s in ((3000, 0), (1000, 2), (2000, 1))
)
x_train, x_val, x_test = noisy(train_set, 0), noisy(val_set, 2), noisy(test_set, 1)


def fit(model: nn.Module, x: np.ndarray, y: np.ndarray, steps: int, T: float | None = None):
    opt = nn.Adam(model.parameters(), lr=1e-2)
    rng = np.random.default_rng(0)
    for _ in range(steps):
        i = rng.integers(0, len(x), 64)
        opt.zero_grad()
        z = model(nn.Tensor(x[i]))
        loss = nn.cross_entropy(z, y[i]) if T is None else ef.distillation_loss(z, y[i], T)
        loss.backward()
        opt.step()
    return model


def logits(model: nn.Module, x: np.ndarray) -> np.ndarray:
    with nn.no_grad():
        return model(nn.Tensor(x)).data


teacher = fit(nn.MLP([64, 256, 256, 10], rng=0), x_train, train_set.labels, 1500)
keep = train_set.labels != 3
v = logits(teacher, x_train[keep])
threes = test_set.labels == 3
print(f"teacher test accuracy {np.mean(logits(teacher, x_test).argmax(1) == test_set.labels):.3f}")


def evaluate(student: nn.Module) -> tuple[float, float]:
    """Mean rank of class 3 on test 3s, and their accuracy after a bias shift for 3."""
    z = logits(student, x_test)
    rank = float(np.mean((z > z[:, 3:4]).sum(axis=1)[threes]))
    zv = logits(student, x_val)
    shifts = np.arange(0.0, 16.5, 0.5)  # chosen on validation data, as the paper tuned it
    best = max(
        shifts, key=lambda b: np.mean((zv + b * (np.arange(10) == 3)).argmax(1) == val_set.labels)
    )
    pred = (z + best * (np.arange(10) == 3)).argmax(axis=1)
    return rank, float(np.mean(pred[threes] == 3))


temperatures = [1.0, 2.0, 4.0, 8.0, 20.0]
hard_rank, hard_acc = evaluate(
    fit(nn.MLP([64, 32, 10], rng=5), x_train[keep], train_set.labels[keep], 800)
)
results = [
    evaluate(fit(nn.MLP([64, 32, 10], rng=5), x_train[keep], v, 800, T)) for T in temperatures
]
ranks = np.array([r for r, _ in results])
accs = np.array([a for _, a in results])
print(f"hard labels:  rank of '3' {hard_rank:.2f}, 3s right after bias shift {hard_acc:.2f}")
for T, (r, a) in zip(temperatures, results, strict=True):
    print(f"T = {T:4.0f}:     rank of '3' {r:.2f}, 3s right after bias shift {a:.2f}")
assert hard_rank > 6.0  # without soft targets, 3 is among the least likely classes
assert np.all(np.diff(ranks) < 0)  # hotter targets carry more about the unseen class
assert ranks[-1] < 0.4 * hard_rank
assert accs.max() > hard_acc + 0.2

# %%
# An independent check
# --------------------
# The gradient of the soft term with respect to the student logits is
# :math:`T (q_T - p_T) / N`, and at very high temperature it tends to
# :math:`(z - v) / (K N)` for zero-mean logits. Both are checked against the
# autograd gradient, and the whole loss against finite differences.

rng = np.random.default_rng(7)
z0, v0 = rng.normal(size=(5, 10)), rng.normal(size=(5, 10))
for T in (1.0, 4.0):
    s = nn.Tensor(z0, requires_grad=True)
    ef.distillation_loss(s, v0, T).backward()
    closed = T * (ef.soft_targets(z0, T) - ef.soft_targets(v0, T)) / 5
    assert np.allclose(s.grad, closed, atol=1e-10)
zc, vc = z0 - z0.mean(1, keepdims=True), v0 - v0.mean(1, keepdims=True)
s = nn.Tensor(zc, requires_grad=True)
ef.distillation_loss(s, vc, 1e5).backward()
assert np.allclose(s.grad, (zc - vc) / (10 * 5), atol=1e-6)
y0 = rng.integers(0, 10, 5)
assert nn.gradcheck(
    lambda t: ef.distillation_loss(t, v0, 3.0, 0.7, y0), [nn.Tensor(z0, True)]
).passed
print("gradient = T (q - p) / N; high T = logit matching; gradcheck passed")

example = logits(teacher, x_test[threes][:1])[0]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
for T in (1.0, 4.0, 20.0):
    ax1.plot(range(10), ef.soft_targets(example, T), marker="o", label=f"T = {T:g}")
ax1.set_xticks(range(10))
ax1.set_xlabel("class")
ax1.set_ylabel("teacher probability")
ax1.set_title("Soft targets for one test 3")
ax1.legend()
plots.plot_sweep(
    np.array(temperatures),
    {"distilled student": ranks},
    baseline=hard_rank,
    xlabel="temperature T",
    ylabel="rank of class 3 on test 3s (0 = top)",
    log=True,
    ax=ax2,
)
ax2.set_title("A digit the student never saw")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that for large :math:`T`,
# :math:`T(q_{T,i} - p_{T,i}) \approx (z_i - v_i)/K` when both logit vectors
# have zero mean. What extra term appears when they do not?
#
# A worked solution is in :doc:`/exercises/efficiency`.
