r"""
Posterior collapse and KL annealing (2016)
==========================================

Bowman et al. put a VAE around an LSTM language model and found that the KL term
went to zero: a strong autoregressive decoder models the sentence without the code, so
the cheapest optimum sets :math:`q(z \mid x) = p(z)`. Their two remedies were to anneal
the KL weight from 0 to 1 and to drop decoder input words, which forces the decoder to
lean on :math:`z`:

.. math::

    \mathcal L_\beta = \mathbb E_q[\log p(x \mid z)]
    - \beta_t \,\mathrm{KL}(q(z \mid x) \,\|\, p(z)), \qquad
    \beta_t = \min(1, t / T_{\text{warm}}).

Here a GRU text VAE reads synthetic sentences whose words all come from one of four
topics. Storing the topic costs at least :math:`\log 4` nats of KL. Collapse shows as a
KL below that line and as reconstructions that forget the topic.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import autoencoders as ae
from generativeaikit import neural as nn
from generativeaikit.autoencoders.visualizers import plot_curves

# %%
# Three runs
# ----------
# The plain ELBO, KL annealing alone, and annealing with 40% word dropout.

data = ae.topic_sentences(512, seed=0)
print("e.g.:", data.decode(data.tokens[0]), "|", data.decode(data.tokens[1]))
settings = {"plain ELBO": {}, "annealing": {"warmup": 400},
            "annealing + word dropout": {"warmup": 400, "word_dropout": 0.4}}  # fmt: skip
runs, accuracy = {}, {}
for name, options in settings.items():
    model = ae.TextVAE(len(data.vocab), rng=0)
    runs[name] = ae.train_text_vae(model, data.tokens, 800, lr=1e-2, **options)
    with nn.no_grad():
        mean = model.encode(data.tokens)[0].data
    first = model.greedy(mean, 6)[:, 0]  # the first word reconstructed from the code
    accuracy[name] = float(((first - 3) // 6 == data.topics).mean())
    kl = runs[name].kl[-50:].mean()
    print(f"{name:>25}: KL {kl:.2f} nats, topic of first reconstructed word "
          f"{accuracy[name]:.0%}  e.g. '{data.decode(model.greedy(mean[:1], 6)[0])}'")  # fmt: skip

# %%
# Collapse and its cure
# ---------------------
# Without annealing the KL collapses below :math:`\log 4` and the reconstruction loses
# the topic; with both remedies the code keeps it.

plain, cured = runs["plain ELBO"], runs["annealing + word dropout"]
assert plain.kl[-50:].mean() < 0.25 < np.log(4) < cured.kl[-50:].mean()
assert accuracy["plain ELBO"] < 0.7 and accuracy["annealing + word dropout"] > 0.95

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
steps = np.arange(800)
plot_curves({n: (steps, np.convolve(r.kl, np.ones(20) / 20, mode="same"))
             for n, r in runs.items()}, reference=float(np.log(4)),
            reference_label="log 4 (the topic)", ylabel="KL (nats per sentence)",
            ax=left)  # fmt: skip
right.bar(range(3), list(accuracy.values()), color=["#dc2626", "#94a3b8", "#2563eb"])
right.axhline(0.25, color="#94a3b8", linestyle="--")
right.set(xticks=range(3), xticklabels=["plain", "anneal", "anneal + drop"],
          ylabel="topic kept in reconstruction", ylim=(0, 1.05))  # fmt: skip
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Raise ``word_dropout`` to 1.0 (the decoder sees no words at all). What does the KL
# converge to, and how does it compare with the entropy of the sentences?
#
# A worked solution is in :doc:`/exercises/autoencoders`.
