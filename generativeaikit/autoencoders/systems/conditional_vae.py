"""Conditional and semi-supervised VAEs (Kingma et al. 2014; Sohn et al. 2015).

Giving the label :math:`y` to both the encoder and the decoder of a VAE leaves the latent
:math:`z` to describe everything else, such as position or style. The class can then be chosen
when sampling. With a classifier :math:`q(y \\mid x)` the same model also learns from inputs
without labels, by averaging its bound over the possible classes:

.. math::

    \\log p(x) \\ge \\sum_y q(y \\mid x) \\, \\mathcal L(x, y) + H[q(y \\mid x)], \\qquad
    \\mathcal L(x, y) = \\mathbb E_{q(z \\mid x, y)} \\log p(x \\mid y, z)
    - \\mathrm{KL}(q(z \\mid x, y) \\,\\|\\, p(z)) + \\log p(y) .

References
----------
Kingma, D. P., Rezende, D. J., Mohamed, S. and Welling, M. (2014). Semi-supervised learning
with deep generative models. *NIPS* 27.

Sohn, K., Lee, H. and Yan, X. (2015). Learning structured output representation using deep
conditional generative models. *NIPS* 28.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ... import _validation
from ... import neural as nn
from ...constants import DEFAULT_SEED
from ..core.base import ConditionalVAETraining, FloatArray, IntArray
from ..utils.losses import bernoulli_nll, gaussian_kl
from .vae import reparameterize

__all__ = ["ConditionalVAE", "train_conditional_vae"]


class ConditionalVAE(nn.Module):
    """A VAE of binary inputs whose encoder and decoder also see the class label.

    Parameters
    ----------
    data_dim : int
        The number of binary features.
    n_classes : int
        The number of classes, assumed equally likely.
    latent_dim : int
        The number of Gaussian latents.
    hidden : sequence of int
        The hidden widths of the encoder and of the classifier; the decoder uses them
        reversed.
    rng : int or numpy.random.Generator
        The seed of the initial weights.

    Examples
    --------
    >>> import numpy as np
    >>> model = ConditionalVAE(6, n_classes=3, latent_dim=2, hidden=(8,), rng=0)
    >>> model.sample(np.array([0, 2])).shape, model.classify(np.zeros((4, 6))).shape
    ((2, 6), (4, 3))
    """

    def __init__(
        self,
        data_dim: int,
        n_classes: int,
        latent_dim: int,
        hidden: Sequence[int] = (32,),
        rng: int | np.random.Generator = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        _validation.integer(data_dim, "data_dim", minimum=1)
        _validation.integer(n_classes, "n_classes", minimum=2)
        _validation.integer(latent_dim, "latent_dim", minimum=1)
        gen = np.random.default_rng(rng)
        self.n_classes, self.latent_dim = n_classes, latent_dim
        widths = list(hidden)
        self.encoder = nn.MLP([data_dim + n_classes, *widths, 2 * latent_dim], "tanh", rng=gen)
        self.decoder = nn.MLP([latent_dim + n_classes, *widths[::-1], data_dim], "tanh", rng=gen)
        self.classifier = nn.MLP([data_dim, *widths, n_classes], "tanh", rng=gen)

    def _one_hot(self, labels: IntArray) -> FloatArray:
        _validation.array(labels, "labels", ndim=1, kind="iu")
        if np.min(labels) < 0 or np.max(labels) >= self.n_classes:
            raise ValueError("labels must lie in 0 .. n_classes - 1")
        out: FloatArray = np.eye(self.n_classes)[labels]
        return out

    def bound(self, x: FloatArray, labels: IntArray, eps: FloatArray) -> nn.Tensor:
        """The one-sample lower bound :math:`\\mathcal L(x, y)` on :math:`\\log p(x, y)`.

        Parameters
        ----------
        x : numpy.ndarray
            ``(n, data_dim)`` binary inputs.
        labels : numpy.ndarray
            ``(n,)`` integer classes.
        eps : numpy.ndarray
            ``(n, latent_dim)`` standard normal noise.

        Returns
        -------
        Tensor
            ``(n,)`` bounds in nats.
        """
        y = self._one_hot(labels)
        stats = self.encoder(nn.Tensor(np.concatenate([x, y], axis=1)))
        mean, log_var = stats[:, : self.latent_dim], stats[:, self.latent_dim :]
        z = reparameterize(mean, log_var, eps)
        logits = self.decoder(nn.concat([z, nn.Tensor(y)], axis=1))
        out: nn.Tensor = -(bernoulli_nll(logits, x) + gaussian_kl(mean, log_var)) - np.log(
            self.n_classes
        )
        return out

    def unlabelled_bound(self, x: FloatArray, eps: FloatArray) -> nn.Tensor:
        """The lower bound on :math:`\\log p(x)`, averaged over the classes by the classifier.

        Parameters
        ----------
        x : numpy.ndarray
            ``(n, data_dim)`` binary inputs.
        eps : numpy.ndarray
            ``(n, latent_dim)`` standard normal noise, shared by the classes.

        Returns
        -------
        Tensor
            ``(n,)`` bounds in nats.
        """
        n, k = len(x), self.n_classes
        every = np.repeat(np.arange(k), n)
        each = self.bound(np.tile(x, (k, 1)), every, np.tile(eps, (k, 1)))
        log_q = nn.log_softmax(self.classifier(nn.Tensor(x)), axis=-1)
        values = nn.reshape(each, (k, n)).transpose(1, 0)
        out: nn.Tensor = (nn.exp(log_q) * (values - log_q)).sum(axis=-1)
        return out

    def classify(self, x: FloatArray) -> FloatArray:
        """The class probabilities :math:`q(y \\mid x)`.

        Parameters
        ----------
        x : numpy.ndarray
            ``(n, data_dim)`` inputs.

        Returns
        -------
        numpy.ndarray
            ``(n, n_classes)`` probabilities.
        """
        with nn.no_grad():
            out: FloatArray = nn.softmax(self.classifier(nn.Tensor(x)), axis=-1).data
        return out

    def sample(self, labels: IntArray, seed: int = DEFAULT_SEED) -> FloatArray:
        """Generate one input of each requested class.

        Parameters
        ----------
        labels : numpy.ndarray
            ``(n,)`` integer classes.
        seed : int
            The seed of the latents.

        Returns
        -------
        numpy.ndarray
            ``(n, data_dim)`` feature probabilities.
        """
        _validation.seed(seed)
        z = np.random.default_rng(seed).normal(size=(len(labels), self.latent_dim))
        with nn.no_grad():
            code = np.concatenate([z, self._one_hot(labels)], axis=1)
            out: FloatArray = nn.sigmoid(self.decoder(nn.Tensor(code))).data
        return out


def train_conditional_vae(
    model: ConditionalVAE,
    data: FloatArray,
    labels: IntArray,
    steps: int,
    unlabelled: FloatArray | None = None,
    classifier_weight: float = 1.0,
    lr: float = 1e-2,
    batch_size: int = 32,
    seed: int = DEFAULT_SEED,
) -> ConditionalVAETraining:
    """Train a :class:`ConditionalVAE` with Adam, on labelled and optionally unlabelled data.

    The loss is the negative bound on the labelled batch, plus ``classifier_weight`` times the
    cross-entropy of the classifier, plus the negative bound on an unlabelled batch.

    Parameters
    ----------
    model : ConditionalVAE
        Updated in place.
    data : numpy.ndarray
        ``(n, data_dim)`` binary inputs with labels.
    labels : numpy.ndarray
        ``(n,)`` integer classes.
    steps : int
        The number of Adam steps.
    unlabelled : numpy.ndarray, optional
        ``(m, data_dim)`` binary inputs without labels. By default there are none.
    classifier_weight : float
        The weight of the classifier's cross-entropy.
    lr : float
        The Adam learning rate.
    batch_size : int
        The size of the labelled and of the unlabelled minibatch (sampled with replacement).
    seed : int
        The seed of the minibatches and the noise.

    Returns
    -------
    ConditionalVAETraining
        The loss and its two labelled terms at every step.

    Examples
    --------
    >>> import numpy as np
    >>> y = np.arange(60) % 2
    >>> x = np.repeat(y[:, None], 4, axis=1).astype(float)
    >>> model = ConditionalVAE(4, n_classes=2, latent_dim=1, hidden=(8,), rng=0)
    >>> r = train_conditional_vae(model, x, y, steps=100)
    >>> model.sample(np.array([0, 1])).round().tolist()
    [[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]
    """
    _validation.array(data, "data", ndim=2, kind="f")
    _validation.array(labels, "labels", shape=(len(data),), kind="iu")
    _validation.integer(steps, "steps", minimum=1)
    _validation.positive(classifier_weight, "classifier_weight")
    _validation.positive(lr, "lr")
    _validation.integer(batch_size, "batch_size", minimum=1)
    _validation.seed(seed)
    if unlabelled is not None:
        _validation.array(unlabelled, "unlabelled", shape=(None, data.shape[1]), kind="f")
    rng = np.random.default_rng(seed)
    opt = nn.Adam(model.parameters(), lr=lr)
    curves = np.empty((3, steps))
    for step in range(steps):
        pick = rng.integers(0, len(data), size=batch_size)
        x, y = data[pick], labels[pick]
        opt.zero_grad()
        bound = model.bound(x, y, rng.normal(size=(batch_size, model.latent_dim))).mean()
        entropy = nn.cross_entropy(model.classifier(nn.Tensor(x)), y)
        loss = classifier_weight * entropy - bound
        if unlabelled is not None:
            u = unlabelled[rng.integers(0, len(unlabelled), size=batch_size)]
            eps = rng.normal(size=(batch_size, model.latent_dim))
            loss = loss - model.unlabelled_bound(u, eps).mean()
        loss.backward()
        opt.step()
        curves[:, step] = (loss.item(), bound.item(), entropy.item())
    return ConditionalVAETraining(losses=curves[0], bound=curves[1], cross_entropy=curves[2])
