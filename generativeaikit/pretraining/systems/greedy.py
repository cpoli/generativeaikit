"""Greedy layer-wise pretraining: initialize a deep network one autoencoder at a time."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.pretraining.core.base import FloatArray

__all__ = ["DeepSigmoidNet", "greedy_pretrain"]


class DeepSigmoidNet(nn.Module):
    r"""A classifier with sigmoid hidden layers, as deep networks were built before 2010.

    Weights start uniform in :math:`\pm 1/\sqrt{n_\mathrm{in}}`, the usual choice of the
    time. With it the gradient shrinks at every layer on the way down.

    Parameters
    ----------
    sizes
        Width of every layer, from the input to the output logits.
    seed
        Seed of the initial weights.

    Examples
    --------
    >>> net = generativeaikit.pretraining.DeepSigmoidNet([64, 32, 32, 10])
    >>> net(np.zeros((5, 64))).shape, len(net.hidden)
    ((5, 10), 2)
    """

    def __init__(self, sizes: Sequence[int], seed: int = DEFAULT_SEED) -> None:
        super().__init__()
        if len(sizes) < 3:
            raise ValueError("need an input, at least one hidden layer and an output")
        for size in sizes:
            _validation.integer(size, "size", minimum=1)
        _validation.seed(seed)
        rng = np.random.default_rng(seed)
        layers = [nn.Linear(a, b, rng=rng) for a, b in zip(sizes[:-1], sizes[1:], strict=True)]
        for layer, n_in in zip(layers, sizes[:-1], strict=True):
            bound = 1 / np.sqrt(n_in)
            layer.weight.data = rng.uniform(-bound, bound, layer.weight.shape)
        self.hidden, self.out = layers[:-1], layers[-1]

    def forward(self, x: FloatArray) -> nn.Tensor:
        """Class logits.

        Parameters
        ----------
        x
            ``(B, sizes[0])`` inputs.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, sizes[-1])`` logits.
        """
        h = nn.Tensor(x)
        for layer in self.hidden:
            h = nn.sigmoid(layer(h))
        out: nn.Tensor = self.out(h)
        return out


def greedy_pretrain(
    net: DeepSigmoidNet,
    x: FloatArray,
    steps: int = 300,
    batch: int = 64,
    lr: float = 0.01,
    corruption: float = 0.0,
    seed: int = DEFAULT_SEED,
) -> list[FloatArray]:
    r"""Train the hidden layers of ``net`` in place, bottom up, without labels.

    Each layer becomes the encoder of an autoencoder on the output of the trained layers
    below it, with tied weights and the cross-entropy loss:

    .. math:: h = \sigma(Wx + b), \qquad \hat x = \sigma(W^\mathsf{T} h + c)

    The decoder bias :math:`c` is thrown away afterwards. The output layer is not touched.

    Parameters
    ----------
    net
        The network to initialize.
    x
        ``(N, sizes[0])`` unlabelled inputs in ``[0, 1]``.
    steps
        Adam steps per layer.
    batch
        Examples per step.
    lr
        Learning rate.
    corruption
        Probability of setting each input of the autoencoder to zero. Above 0 this is the
        denoising autoencoder.
    seed
        Seed of the batches and the corruption.

    Returns
    -------
    list of numpy.ndarray
        The reconstruction loss of each layer at every step, in nats per input unit.

    References
    ----------
    Y. Bengio, P. Lamblin, D. Popovici, H. Larochelle, "Greedy layer-wise training of deep
    networks", *NIPS* 19, 2007, 153-160.

    Examples
    --------
    >>> x = np.random.default_rng(0).integers(0, 2, (100, 1)) * np.ones((100, 16))
    >>> net = generativeaikit.pretraining.DeepSigmoidNet([16, 8, 8, 2])
    >>> losses = generativeaikit.pretraining.greedy_pretrain(net, x, steps=100)
    >>> len(losses), bool(losses[0][-1] < 0.5 * losses[0][0])
    (2, True)
    """
    _validation.array(x, "x", ndim=2, kind="f")
    _validation.integer(steps, "steps", minimum=1)
    _validation.integer(batch, "batch", minimum=1)
    _validation.positive(lr, "lr")
    _validation.probability(corruption, "corruption")
    if np.any((x < 0) | (x > 1)):
        raise ValueError("x must lie in [0, 1]")
    rng = np.random.default_rng(seed)
    losses = []
    for layer in net.hidden:
        c = nn.Tensor(np.zeros(x.shape[1]), requires_grad=True)
        params = [*layer.parameters(), c]
        opt = nn.Adam(params, lr=lr)
        curve = np.empty(steps)
        for step in range(steps):
            clean = x[rng.integers(0, len(x), batch)]
            seen = clean * (rng.random(clean.shape) >= corruption) if corruption else clean
            h = nn.sigmoid(layer(nn.Tensor(seen)))
            z = h @ layer.weight.transpose() + c
            # Cross-entropy of a sigmoid output, written in the logit z.
            loss = (nn.softplus(z) - z * clean).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            curve[step] = loss.item()
        losses.append(curve)
        with nn.no_grad():
            x = nn.sigmoid(layer(nn.Tensor(x))).data
    return losses
