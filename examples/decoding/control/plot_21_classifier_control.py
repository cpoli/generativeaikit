r"""
Controlled decoding with a classifier: PPLM, GeDi and FUDGE (2019-2021)
=======================================================================

To steer a language model towards an attribute :math:`a` without retraining
it, use Bayes' rule at every token:

.. math::

   P(x_t \mid x_{<t}, a) \propto P(x_t \mid x_{<t})\, P(a \mid x_{\le t})^{\omega} .

PPLM (Dathathri et al.) followed the gradient of a classifier through the
hidden states. GeDi (Krause et al.) got the classifier from a class-conditional
language model, which scores every next token in one pass per class. FUDGE
(Yang and Klein) trained a classifier on unfinished text. The last two are
shown here, on a mixture of topics whose exact answer is known.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.decoding.utils import softmax
from generativeaikit.decoding.visualizers import plots

dec = generativeaikit.decoding
lm = dec.random_topic_lm(3, 12, seed=0, concentration=0.5)
codes = [np.array([12 + k]) for k in range(3)]
target = 1


def classifier(text):
    """P(topic = target | text), zero for text with a topic marker."""
    return float(lm.posterior(text)[target]) if np.all(text < 12) else 0.0


fudge = dec.fudge_discriminator(classifier, lm.vocab_size)
gedi = dec.gedi_discriminator(lm, codes, target)

# %%
# Bayes' rule is exact at strength one
# ------------------------------------
# Both discriminators turn the mixture into the model of the target topic,
# which is what the model says after that topic's marker.

prefix = np.array([3, 7])
wanted = softmax(lm.logits(np.concatenate([codes[target], prefix])))
for name, d in (("FUDGE", fudge), ("GeDi", gedi)):
    got = softmax(dec.control_processor(d)(prefix[:1], prefix[1:], lm.logits(prefix)))
    print(f"{name}: largest error {np.max(np.abs(got - wanted)):.1e}")
    assert np.allclose(got, wanted, rtol=1e-6, atol=1e-12)

# %%
# Too much control is wrong too
# -----------------------------
# A larger strength gives text that the classifier is surer about. But it also
# moves the next-token distribution away from the true model of the topic, by
# favouring the words that are most typical of it. The distance (total variation,
# over prefixes of real on-topic text) is zero only at strength one.

strengths = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 8.0])
empty = np.array([], dtype=int)
real = [dec.generate(lm, codes[target], 8, seed).tokens for seed in range(20)]
prefixes = [x[:n] for x in real for n in range(8)]
exact = [softmax(lm.logits(np.concatenate([codes[target], x]))) for x in prefixes]
on_topic, distance = [], []
for w in strengths:
    process = dec.control_processor(gedi, float(w))
    texts = [dec.generate(lm, empty, 8, seed, processors=[process]) for seed in range(150)]
    on_topic.append(np.mean([classifier(g.tokens) for g in texts]))
    steered = [softmax(process(empty, x, lm.logits(x))) for x in prefixes]
    gaps = [np.abs(p - q).sum() / 2 for p, q in zip(steered, exact, strict=True)]
    distance.append(np.mean(gaps))
    print(f"strength {w:.1f}: P(topic) {on_topic[-1]:.2f}, distance {distance[-1]:.3f}")
assert on_topic[0] < 0.45 and on_topic[2] > 0.8 and on_topic[-1] > 0.95
assert np.argmin(distance) == 2 and np.isclose(distance[2], 0, atol=1e-12)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_curves(
    strengths, {"GeDi": np.array(on_topic)}, "strength", "P(target topic | text)", ax=axes[0]
)
axes[0].set_title("Attribute")
plots.plot_curves(
    strengths, {"GeDi": np.array(distance)}, "strength", "total variation distance", ax=axes[1]
)
axes[1].set_title("Distance from the true topic model")
for ax in axes:
    ax.axvline(1.0, color="0.7", ls=":")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# With a vocabulary of 50,000 tokens and two classes, how many classifier or
# model evaluations does one token cost with FUDGE on all tokens, FUDGE on the
# top 200, and GeDi? Check GeDi's count by wrapping the model.
#
# A worked solution is in :doc:`/exercises/decoding`.
