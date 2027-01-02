r"""
Sequence-level distillation (2016)
==================================

Distillation as Hinton described it matches the teacher one token at a time, after prefixes
taken from the corpus. Kim and Rush asked the student to match the teacher's distribution over
whole sequences instead:

.. math::

   \mathcal L = -\sum_{y} p_T(y \mid x) \log p_S(y \mid x)
   \approx -\log p_S(\hat y \mid x), \qquad
   \hat y \approx \arg\max_y p_T(y \mid x) .

The sum has too many terms, so they kept one: the output :math:`\hat y` that the teacher finds
by search. In practice the teacher rewrites the training set and the student trains on it with
the ordinary loss. Here a student half as wide and half as deep continues prompts of 16
characters, trained in three ways: on the corpus, on the teacher's next-token distributions, and
on the teacher's own continuations (greedy ones here, where the paper used beam search).
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import efficiency as ef
from generativeaikit import neural as nn
from generativeaikit.efficiency.visualizers import plots

teacher = ef.load_gpt()
train, val = ef.corpus("train"), ef.corpus("val")
PROMPT, NEW, VOCAB = 16, 17, teacher.config.vocab


def windows(ids: np.ndarray, n: int, seed: int) -> np.ndarray:
    """``n`` random windows of a prompt and its true continuation."""
    start = np.random.default_rng(seed).integers(0, ids.size - 40, n)
    return ids[start[:, None] + np.arange(PROMPT + NEW)]


def logits(model: nn.TinyGPT, x: np.ndarray) -> np.ndarray:
    """Next-token scores over the continuation only."""
    with nn.no_grad():
        return model(x).data[:, PROMPT - 1 :]


corpus = windows(train, 3000, seed=0)
rewritten = teacher.generate(corpus[:, :PROMPT], NEW, temperature=0)
decode = ef.tokenizer().decode
print("prompt         ", repr(decode(corpus[0, :PROMPT])))
print("corpus goes on ", repr(decode(corpus[0, PROMPT:])))
print("teacher goes on", repr(decode(rewritten[0, PROMPT:])))

# %%
# Three students
# --------------
# They have the same architecture, initial weights, batches and number of steps.


def distil(data: np.ndarray, soft: bool, steps: int = 600) -> nn.TinyGPT:
    """Train a small student on the continuations, with the teacher's soft targets or not."""
    student = nn.TinyGPT(VOCAB, 16, 1, 2, PROMPT + NEW - 1, seed=0)
    opt = nn.AdamW(student.parameters(), lr=1e-2, weight_decay=0.0)
    rng = np.random.default_rng(0)
    for k in range(steps):
        opt.lr = 5e-3 * (1 + np.cos(np.pi * k / steps))
        batch = data[rng.integers(0, len(data), 32)]
        x, y = batch[:, :-1], batch[:, PROMPT:].reshape(-1)
        opt.zero_grad()
        z = student(x)[:, PROMPT - 1 :].reshape(-1, VOCAB)
        if soft:
            loss = ef.distillation_loss(z, logits(teacher, x).reshape(-1, VOCAB))
        else:
            loss = nn.cross_entropy(z, y)
        loss.backward()
        opt.step()
    return student


students = {
    "corpus": distil(corpus, soft=False),
    "word-level": distil(corpus, soft=True),
    "sequence-level": distil(rewritten, soft=False),
}
print(f"teacher {teacher.num_parameters()}, student {students['corpus'].num_parameters()}")

# %%
# What each one writes
# --------------------
# On new prompts, compare the student's greedy continuation with the teacher's, and ask the
# student how probable its own continuation is.

prompts = windows(val, 200, seed=1)[:, :PROMPT]


def log_prob(model: nn.TinyGPT, seq: np.ndarray) -> np.ndarray:
    """Log probability of each continuation."""
    lp = nn.log_softmax(nn.Tensor(logits(model, seq[:, :-1]))).data
    return np.take_along_axis(lp, seq[:, PROMPT:, None], -1)[..., 0].sum(axis=1)


reference = teacher.generate(prompts, NEW, temperature=0)
match, mode = {}, {}
for name, student in students.items():
    written = student.generate(prompts, NEW, temperature=0)
    match[name] = float(np.mean(written[:, PROMPT:] == reference[:, PROMPT:]))
    mode[name] = float(np.exp(log_prob(student, written)).mean())
    print(
        f"{name:15s} same tokens as the teacher {match[name]:.2f},"
        f" probability of its greedy output {mode[name]:.1e}"
    )
assert match["sequence-level"] > match["word-level"] + 0.05
assert mode["sequence-level"] > 100 * max(mode["word-level"], mode["corpus"])

# %%
# One sure answer, not the best one
# ---------------------------------
# Kim and Rush found that beam search was hardly needed after this training, because the student
# puts so much of its probability on its greedy output. The same concentration appears here. It
# says nothing about quality, so let the teacher judge each text too.

quality = {
    name: float(log_prob(teacher, s.generate(prompts, NEW, temperature=0)).mean())
    for name, s in {**students, "teacher": teacher}.items()
}
for name, value in quality.items():
    print(f"{name:15s} log probability of its text under the teacher {value:.1f}")
assert quality["sequence-level"] > max(quality["corpus"], quality["word-level"]) + 1
assert quality["teacher"] > quality["sequence-level"] + 1

# %%
# An independent check
# --------------------
# The approximation keeps one term of the sum. On a problem small enough to enumerate (three
# tokens, sequences of length 4), the full sequence-level loss of a teacher and a student
# without memory is four times the word-level one.

rng = np.random.default_rng(0)
p, q = rng.dirichlet(np.ones(3)), rng.dirichlet(np.ones(3))
every = np.stack(np.meshgrid(*[np.arange(3)] * 4), -1).reshape(-1, 4)
full = -np.sum(p[every].prod(axis=1) * np.log(q[every]).sum(axis=1))
print(f"81 sequences: {full:.4f}, four words: {-4 * np.sum(p * np.log(q)):.4f}")
assert np.isclose(full, -4 * np.sum(p * np.log(q)), rtol=1e-6)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_bars(match, ylabel="tokens equal to the teacher's", highlight="sequence-level", ax=ax1)
ax1.set_title("Greedy continuations of new prompts")
plots.plot_bars(mode, ylabel="mean probability", highlight="sequence-level", ax=ax2)
ax2.set_yscale("log")
ax2.set_title("Probability of the student's own greedy output")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# A teacher gives probability 0.4 to "a b", 0.35 to "c d" and 0.25 to "c e". What does a student
# trained on the teacher's best sequence output greedily? And one that matches the teacher's
# distribution of each word exactly?
#
# A worked solution is in :doc:`/exercises/efficiency`.
