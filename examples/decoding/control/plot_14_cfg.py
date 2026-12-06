r"""
Classifier-free guidance for language models (2023)
===================================================

Ho and Salimans steered diffusion models by extrapolating from an
unconditional prediction toward a conditional one. Sanchez et al. applied the
same rule to next-token logits, with the prompt as the condition:

.. math::

   \log \tilde p(x \mid c) = \log p(x) + s\,\big(\log p(x \mid c) - \log p(x)\big).

Scale :math:`s = 1` is ordinary decoding, and :math:`s > 1` follows the prompt
more closely. A *negative prompt* replaces :math:`p(x)` with
:math:`p(x \mid c^-)` and steers away from :math:`c^-`.

The test bed is a mixture of Markov chains, one per topic, where a marker
token picks the topic and the posterior over topics is exact.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.decoding.visualizers import plots

dec = generativeaikit.decoding
lm = dec.random_topic_lm(4, 12, seed=0, concentration=1.0)
prompt = np.array([lm.n_words])  # the marker of topic 0


def adherence(scale, negative=()):
    """Mean topic posterior of 40 sampled 8-word continuations."""
    proc = dec.cfg_processor(lm, scale, negative_prompt=negative)
    rng = np.random.default_rng(0)
    post = []
    for _ in range(40):
        words = dec.generate(lm, prompt, 8, rng, processors=[proc]).tokens
        post.append(lm.posterior(words))
    return np.mean(post, axis=0)


# %%
# Stronger adherence to the topic
# -------------------------------
# Sample 40 continuations of 8 words at each scale and average the posterior
# of topic 0 given the generated words.

scales = np.array([0.0, 1.0, 1.5, 2.0, 3.0])
on_topic = [float(adherence(float(s))[0]) for s in scales]
for s, p in zip(scales, on_topic, strict=True):
    print(f"scale {s}: P(topic 0 | words) = {p:.2f}")
assert on_topic[-1] > on_topic[1] > on_topic[0]

# %%
# A negative prompt
# -----------------
# Topic 1's marker as a negative prompt pushes the words away from topic 1.

plain = adherence(2.0)
negative = adherence(2.0, negative=[lm.n_words + 1])
print(f"P(topic 1): {plain[1]:.3f} without, {negative[1]:.3f} with the negative prompt")
assert negative[1] < plain[1]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_curves(
    scales, {"topic 0": np.array(on_topic)}, "guidance scale", "posterior", ax=axes[0]
)
axes[0].set_title("Adherence to the prompted topic")
x = np.arange(lm.n_topics)
axes[1].bar(x - 0.2, plain, 0.4, color="#94a3b8", label="no negative prompt")
axes[1].bar(x + 0.2, negative, 0.4, color="#2563eb", label="negative prompt = topic 1")
axes[1].set(xlabel="topic", ylabel="mean posterior", title="Scale 2 with a negative prompt")
axes[1].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that the CFG logits at :math:`s` are those of the distribution
# proportional to :math:`p(x \mid c)^s\, p(x)^{1 - s}`, and that
# :math:`s = 0` gives the unconditional model.
#
# A worked solution is in :doc:`/exercises/decoding`.
