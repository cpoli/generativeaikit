r"""
Attention is not explanation (Jain and Wallace, 2019)
=====================================================

Attention weights look like an explanation: a distribution over the input
tokens, read off for free. Jain and Wallace tested two things an explanation
should satisfy. It should agree with other importance measures (they compared
Kendall's :math:`\tau` against gradient importance), and different weights
should give different predictions. They searched for *adversarial* attention
:math:`\tilde a` far from the model's :math:`a` that leaves the output alone,

.. math::

   \max_{\tilde a}\ \mathrm{JSD}(\tilde a, a)
   \quad\text{s.t.}\quad |\hat y(\tilde a) - \hat y(a)| \le \epsilon,

and often found one. Wiegreffe and Pinter (2019) replied that existence of
an alternative is not proof that the model's own weights carry nothing.

The model is a one-layer additive-attention classifier: is a sequence of 12
tokens richer in tokens 0-3 than in tokens 4-7?
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.interpretability import (
    adversarial_attention,
    attention_task,
    attention_weights,
    gradient_importance,
    kendall_tau,
    permutation_change,
    train_attention_classifier,
)
from generativeaikit.interpretability.visualizers import plot_bars

ids, labels = attention_task(2000, seed=0)
model = train_attention_classifier(ids[:1500], labels[:1500], vocab=20, steps=300, seed=0)
test, test_labels = ids[1500:1600], labels[1500:1600]
with nn.no_grad():
    accuracy = np.mean(model(test).data.argmax(axis=1) == test_labels)
print(f"test accuracy {accuracy:.3f}, {model.num_parameters()} parameters")
assert accuracy > 0.95

# %%
# Agreement with the gradient
# ---------------------------
# Kendall's tau between attention and gradient importance, per example. Here
# the two agree moderately; Jain and Wallace found weaker agreement in
# recurrent encoders, whose hidden states mix the tokens.

tau = np.array(
    [
        kendall_tau(a, g)
        for a, g in zip(
            attention_weights(model, test), gradient_importance(model, test), strict=True
        )
    ]
)
print(f"median tau {np.median(tau):.3f}")
assert tau.min() >= -1 and tau.max() <= 1

# %%
# Shuffled and adversarial attention
# ----------------------------------
# Randomly permuting each example's weights moves p(y=1) by under 0.01 for
# about half the examples. The adversarial search finds weights with a large
# Jensen-Shannon distance from the original while the output moves by at
# most 0.01.

change = permutation_change(model, test, seed=0)
adv = adversarial_attention(model, test[:40], tolerance=0.01, seed=0)
print(f"permutation: median change {np.median(change):.4f}")
print(
    f"adversarial: median JSD {np.median(adv.jsd):.3f}, largest output change "
    f"{adv.output_change.max():.4f}"
)
assert np.median(adv.jsd) > 0.3
assert adv.output_change.max() <= 0.01 + 1e-9
assert np.allclose(adv.adversarial.sum(axis=1), 1.0)

i = int(np.argmax(adv.jsd))
fig, (a0, a1) = plt.subplots(1, 2, figsize=(10, 3.2))
plot_bars(adv.original[i], [str(t) for t in test[i]], a0, title="model's attention")
plot_bars(
    adv.adversarial[i], [str(t) for t in test[i]], a1, title=f"adversarial, JSD {adv.jsd[i]:.2f}"
)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Wiegreffe and Pinter's control: freeze the attention to uniform weights and
# retrain only the rest. Does accuracy drop on this task? What would that say
# about attention here?
#
# A worked solution is in :doc:`/exercises/interpretability`.
