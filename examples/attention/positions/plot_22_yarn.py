r"""
YaRN: scaling each rotary frequency by its need (Peng et al., 2023)
===================================================================

Position interpolation divides every rotary frequency by the context scale :math:`s`.
That keeps the slow pairs inside the range seen in training, but it also slows the fast
pairs, which had already turned many times and told neighbouring tokens apart. YaRN
decides pair by pair, from the number of turns each makes over the training context
:math:`L`:

.. math::

   \theta_i' = \Bigl[\gamma_i + \frac{1-\gamma_i}{s}\Bigr]\theta_i , \qquad
   \gamma_i = \begin{cases} 1 & L\theta_i/2\pi > \beta_{\text{fast}} \\
   0 & L\theta_i/2\pi < \beta_{\text{slow}} \end{cases}

with a linear ramp between the two, and multiplies the logits by
:math:`(0.1\ln s + 1)^2` to keep the attention sharp over more tokens. The paper extends
Llama 2 to 128k tokens by fine-tuning.

Here one rotary layer is trained at length 16 on two jobs at once, copying the previous
token and recalling the first one, and is then run at length 64 with no further training.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.attention import RotaryAttention, YaRNAttention, yarn_frequencies

# %%
# Which pairs to slow down
# ------------------------
# The context is tiny, so the thresholds are too: pairs that turn more than once in 16
# tokens are left alone, pairs below half a turn are interpolated fully. The paper uses
# 32 and 1 for contexts of thousands of tokens.
LENGTH, SCALE, BASE, HEAD = 16, 4, 100.0, 16
RAMP = {"beta_fast": 1.0, "beta_slow": 0.5}
theta = BASE ** (-np.arange(0, HEAD, 2) / HEAD)
yarn = yarn_frequencies(HEAD, SCALE, LENGTH, BASE, **RAMP)
turns = LENGTH * theta / (2 * np.pi)
print("turns over the training context:", np.round(turns, 2))
print("theta' / theta:                 ", np.round(yarn / theta, 2))
assert np.isclose(yarn[turns > 1], theta[turns > 1], rtol=1e-6).all()
assert np.isclose(yarn[turns < 0.5], theta[turns < 0.5] / SCALE, rtol=1e-6).all()

# %%
# A near job and a far job
# ------------------------
# At every position the model names the previous token (needs fast pairs) and the token
# that opened the sequence, marked by its own symbol (needs to reach any distance).
VOCAB = 8


class Layer(nn.Module):
    """Embedding, one attention layer and two read-outs."""

    def __init__(self, seed, attention=RotaryAttention, **options):
        super().__init__()
        gen = np.random.default_rng(seed)
        self.embed = nn.Embedding(2 * VOCAB, 2 * HEAD, rng=gen, std=0.25)
        self.attention = attention(2 * HEAD, 2, rng=gen, base=BASE, **options)
        self.out = nn.Linear(2 * HEAD, 2 * VOCAB, rng=gen)

    def forward(self, x):
        logits = self.out(self.attention(self.embed(x)))
        return logits[..., :VOCAB], logits[..., VOCAB:]


def text(rng, n, length):
    x = rng.integers(0, VOCAB, (n, length))
    first = x[:, :1].copy()
    x[:, 0] += VOCAB
    return x, x[:, :-1] % VOCAB, np.repeat(first, length - 1, axis=1)


def batches(rng):
    while True:
        yield text(rng, 64, LENGTH)


def loss(model, batch):
    x, previous, first = batch
    near, far = model(x)
    return nn.cross_entropy(near[:, 1:].reshape(-1, VOCAB), previous.reshape(-1)) + (
        nn.cross_entropy(far[:, 1:].reshape(-1, VOCAB), first.reshape(-1))
    )


def accuracy(model, length):
    x, previous, first = text(np.random.default_rng(9), 200, length)
    with nn.no_grad():
        near, far = (t.data[:, 1:].argmax(-1) for t in model(x))
    half = length // 2
    return (
        float((near[:, half:] == previous[:, half:]).mean()),
        float((far[:, half:] == first[:, half:]).mean()),
    )


methods = {
    "RoPE": (RotaryAttention, {}),
    "interpolation": (RotaryAttention, {"scale": SCALE}),
    "YaRN": (YaRNAttention, {"scale": SCALE, "context": LENGTH, **RAMP}),
}
results = {name: [] for name in methods}
for seed in (0, 1, 2):
    trained = Layer(seed)
    nn.train(
        trained,
        batches(np.random.default_rng(seed)),
        loss,
        nn.Adam(trained.parameters(), lr=3e-3),
        steps=800,
        seed=seed,
        log_every=10**9,
    )
    assert min(accuracy(trained, LENGTH)) > 0.98
    for name, (attention, options) in methods.items():
        longer = Layer(seed, attention, **options)
        longer.load_state_dict(trained.state_dict())
        results[name].append(accuracy(longer, SCALE * LENGTH))
mean = {name: np.mean(r, axis=0) for name, r in results.items()}
for name, (near, far) in mean.items():
    print(f"{name:14s} previous token {near:.2f}   first token {far:.2f}")
assert mean["YaRN"].min() > 0.95
assert mean["interpolation"][0] < 0.6

# %%
# Plain RoPE leaves the trained range on both jobs. Interpolation mostly breaks the near
# job: neighbours now differ by a quarter of the angle. YaRN keeps both.
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
pair = np.arange(HEAD // 2)
axes[0].plot(pair, np.ones_like(theta), "s--", color="0.5", label="RoPE")
axes[0].plot(pair, np.full_like(theta, 1 / SCALE), "o--", label="interpolation")
axes[0].plot(pair, yarn / theta, "D-", label="YaRN")
axes[0].set_xlabel("rotary pair (fast to slow)")
axes[0].set_ylabel("frequency / trained frequency")
axes[0].set_ylim(0, 1.1)
axes[0].legend(frameon=False, loc="center right")
axes[0].set_title("which pairs are slowed")
where = np.arange(len(mean))
for shift, job, label in ((-0.2, 0, "previous token"), (0.2, 1, "first token")):
    axes[1].bar(where + shift, [m[job] for m in mean.values()], 0.38, label=label)
axes[1].axhline(1 / VOCAB, color="0.5", ls="--", lw=1)
axes[1].set_xticks(where, list(mean))
axes[1].set_ylim(0, 1.25)
axes[1].set_ylabel("accuracy")
axes[1].legend(frameon=False, ncols=2, loc="upper center")
axes[1].set_title("trained at 16 tokens, tested at 64 (dashed: chance)")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# By what factor does YaRN multiply the logits when the context grows 32-fold? See
# :doc:`/exercises/attention`.
