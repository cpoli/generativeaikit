"""Deep autoencoders by layerwise pretraining (Hinton and Salakhutdinov 2006).

Deep autoencoders were hard to train from small random weights, because the gradient that
reached the first layers was tiny. The remedy was to train a stack of RBMs first, one layer at
a time (:func:`pretrain_stack`), and then *unroll*
it: the weights give the encoder, their transposes give the decoder, and backpropagation
fine-tunes the whole network. The codes reconstructed images far better than the same number
of principal components.

References
----------
Hinton, G. E. and Salakhutdinov, R. R. (2006). Reducing the dimensionality of data with neural
networks. *Science* 313(5786), 504-507.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ... import _validation
from ... import neural as nn
from ...constants import DEFAULT_SEED
from ..core.base import DBN, RBM, FloatArray
from .autoencoder import Autoencoder
from .rbm import rbm_hidden_probabilities, rbm_visible_probabilities

__all__ = ["pretrain_stack", "unroll"]


def pretrain_stack(
    data: FloatArray,
    hidden_sizes: Sequence[int],
    steps: int,
    lr: float = 0.1,
    batch_size: int = 32,
    seed: int = DEFAULT_SEED,
) -> DBN:
    """Train a stack of RBMs by one-step contrastive divergence, each on the layer below.

    Unlike :func:`~generativeaikit.autoencoders.systems.dbn.greedy_pretrain` it never computes
    exact likelihoods, so the layers can be of any width. It also passes hidden probabilities
    up the stack, not binary samples, because an autoencoder's units are real-valued.

    Parameters
    ----------
    data : numpy.ndarray
        ``(n, d)`` inputs between 0 and 1.
    hidden_sizes : sequence of int
        The width of each RBM's hidden layer, from the bottom up.
    steps : int
        The gradient steps for each RBM.
    lr : float
        The learning rate.
    batch_size : int
        The minibatch size (sampled with replacement).
    seed : int
        The seed of the weights, the minibatches and the samples.

    Returns
    -------
    DBN
        The trained stack.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.default_rng(0).integers(0, 2, size=(50, 6)).astype(float)
    >>> [layer.weights.shape for layer in pretrain_stack(x, (4, 2), steps=10).layers]
    [(6, 4), (4, 2)]
    """
    _validation.array(data, "data", ndim=2, kind="f")
    _validation.integer(steps, "steps", minimum=1)
    _validation.positive(lr, "lr")
    _validation.integer(batch_size, "batch_size", minimum=1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    layers = []
    below = data
    for size in hidden_sizes:
        _validation.integer(size, "hidden_sizes", minimum=1)
        rbm = RBM(
            weights=rng.normal(scale=0.01, size=(below.shape[1], size)),
            visible_bias=np.zeros(below.shape[1]),
            hidden_bias=np.zeros(size),
        )
        for _ in range(steps):
            v0 = below[rng.integers(0, len(below), size=batch_size)]
            h0 = rbm_hidden_probabilities(rbm, v0)
            v1 = rbm_visible_probabilities(rbm, (rng.random(h0.shape) < h0).astype(np.float64))
            h1 = rbm_hidden_probabilities(rbm, v1)
            rbm = RBM(
                weights=rbm.weights + lr * (v0.T @ h0 - v1.T @ h1) / batch_size,
                visible_bias=rbm.visible_bias + lr * (v0 - v1).mean(axis=0),
                hidden_bias=rbm.hidden_bias + lr * (h0 - h1).mean(axis=0),
            )
        layers.append(rbm)
        below = rbm_hidden_probabilities(rbm, below)
    return DBN(tuple(layers))


def _set(layer: nn.Linear, weights: FloatArray, bias: FloatArray) -> None:
    assert layer.bias is not None
    layer.weight.data[:] = weights
    layer.bias.data[:] = bias


def unroll(dbn: DBN) -> Autoencoder:
    """Turn a stack of RBMs into a deep autoencoder with the same weights.

    The encoder goes up the stack and the decoder comes back down it with transposed weights.
    The code units are linear, while the top RBM has sigmoid units. The first decoder layer
    therefore uses :math:`\\sigma(a) \\approx \\tfrac12 + \\tfrac14 a`, which is accurate for
    small codes; fine-tuning corrects the rest.

    Parameters
    ----------
    dbn : DBN
        The pretrained stack. Its top layer gives the code.

    Returns
    -------
    Autoencoder
        A network with sigmoid hidden units and ``"bernoulli"`` outputs, ready for
        :func:`~generativeaikit.autoencoders.systems.autoencoder.train_autoencoder`. The
        encoder and decoder weights are separate copies.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.autoencoders import DBN, init_rbm
    >>> dbn = DBN((init_rbm(6, 4, seed=0), init_rbm(4, 2, seed=1)))
    >>> model = unroll(dbn)
    >>> model.encode(np.zeros((3, 6))).shape, model.reconstruct(np.zeros((3, 6))).shape
    ((3, 2), (3, 6))
    """
    sizes = [layer.weights.shape[0] for layer in dbn.layers] + [dbn.layers[-1].weights.shape[1]]
    model = Autoencoder(sizes, activation="sigmoid", output="bernoulli", rng=0)
    depth = len(dbn.layers)
    for i, rbm in enumerate(dbn.layers):
        up, down = model.encoder.layers[i], model.decoder.layers[depth - 1 - i]
        # The top units feed the decoder linearly: sigmoid(a) is about 1/2 + a/4.
        gain, offset = (0.25, 0.5) if i == depth - 1 else (1.0, 0.0)
        _set(up, rbm.weights, rbm.hidden_bias)
        _set(down, gain * rbm.weights.T, rbm.visible_bias + offset * rbm.weights.sum(axis=1))
    return model
