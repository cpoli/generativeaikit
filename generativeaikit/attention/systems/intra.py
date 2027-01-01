"""Self-attention before the transformer: sentences that attend to themselves.

:class:`DecomposableAttention` (Parikh et al. 2016) compares two sentences by aligning
their words and uses no recurrence at all; :class:`StructuredSelfAttention` (Lin et al.
2017) pools a sentence into several weighted averages, kept apart by
:func:`redundancy_penalty`.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.attention.utils.heads import Array, Rng, as_generator
from generativeaikit.constants import DEFAULT_SEED

__all__ = ["DecomposableAttention", "StructuredSelfAttention", "redundancy_penalty"]


class DecomposableAttention(nn.Module):
    """Attend, compare, aggregate: sentence-pair classification without word order.

    Every word of one sentence is softly aligned with the other through
    ``e_ij = F(a_i) . F(b_j)``, each word is compared with its aligned summary by ``G``, and
    the comparisons are summed, so the result does not depend on the order of the words.

    Parameters
    ----------
    vocab : int
        The number of token ids.
    d_model : int
        The embedding size and the width of ``F``, ``G`` and ``H``.
    n_classes : int
        The number of output classes.
    rng : numpy.random.Generator or int
        The generator, or the seed, of the initial weights.

    References
    ----------
    A. P. Parikh et al., "A decomposable attention model for natural language inference",
    *EMNLP*, 2016.

    Examples
    --------
    >>> import numpy as np
    >>> net = DecomposableAttention(10, 8, 2, rng=0)
    >>> a, b = np.array([[1, 2, 3]]), np.array([[3, 1]])
    >>> bool(np.allclose(net(a, b).data, net(a[:, ::-1], b).data, rtol=1e-5))
    True
    """

    def __init__(self, vocab: int, d_model: int, n_classes: int, rng: Rng = DEFAULT_SEED) -> None:
        super().__init__()
        _validation.integer(vocab, "vocab", minimum=1)
        _validation.integer(d_model, "d_model", minimum=1)
        _validation.integer(n_classes, "n_classes", minimum=1)
        gen = as_generator(rng)
        self.embed = nn.Embedding(vocab, d_model, rng=gen, std=1.0 / np.sqrt(d_model))
        self.f = nn.MLP([d_model, d_model, d_model], activation="relu", rng=gen)
        self.g = nn.MLP([2 * d_model, d_model, d_model], activation="relu", rng=gen)
        self.h = nn.MLP([2 * d_model, d_model, n_classes], activation="relu", rng=gen)

    def scores(self, a: npt.ArrayLike, b: npt.ArrayLike) -> nn.Tensor:
        """The unnormalized alignment ``e_ij`` of every pair of words.

        Parameters
        ----------
        a, b : array_like
            ``(B, S)`` and ``(B, T)`` token ids.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, S, T)`` scores.
        """
        fa, fb = self.f(self.embed(np.asarray(a))), self.f(self.embed(np.asarray(b)))
        out: nn.Tensor = fa @ fb.transpose(0, 2, 1)
        return out

    def forward(self, a: npt.ArrayLike, b: npt.ArrayLike) -> nn.Tensor:
        """Classify the sentence pairs.

        Parameters
        ----------
        a, b : array_like
            ``(B, S)`` and ``(B, T)`` token ids.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, n_classes)`` logits.
        """
        ea, eb = self.embed(np.asarray(a)), self.embed(np.asarray(b))
        e = self.scores(a, b)
        beta = nn.softmax(e) @ eb
        alpha = nn.softmax(e.transpose(0, 2, 1)) @ ea
        v1 = self.g(nn.concat([ea, beta], axis=-1)).sum(axis=1)
        v2 = self.g(nn.concat([eb, alpha], axis=-1)).sum(axis=1)
        out: nn.Tensor = self.h(nn.concat([v1, v2], axis=-1))
        return out


class StructuredSelfAttention(nn.Module):
    """Pool a sentence with ``r`` learned queries: ``A = softmax(W2 tanh(W1 H^T))``, ``M = A H``.

    Each of the ``r`` rows ("hops") is a distribution over the words, so the sentence
    becomes a fixed-size matrix in which every row can look at a different part.

    Parameters
    ----------
    d_model : int
        The size of a word state.
    d_hidden : int
        The width of the ``tanh`` layer.
    hops : int
        The number of rows ``r``.
    rng : numpy.random.Generator or int
        The generator, or the seed, of the initial weights.

    References
    ----------
    Z. Lin et al., "A structured self-attentive sentence embedding", *ICLR*, 2017.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> m, a = StructuredSelfAttention(8, 4, hops=3, rng=0)(nn.Tensor(np.ones((2, 5, 8))))
    >>> m.shape, a.shape
    ((2, 3, 8), (2, 3, 5))
    """

    def __init__(self, d_model: int, d_hidden: int, hops: int, rng: Rng = DEFAULT_SEED) -> None:
        super().__init__()
        _validation.integer(d_model, "d_model", minimum=1)
        _validation.integer(d_hidden, "d_hidden", minimum=1)
        _validation.integer(hops, "hops", minimum=1)
        gen = as_generator(rng)
        self.w1 = nn.Linear(d_model, d_hidden, bias=False, rng=gen)
        self.w2 = nn.Linear(d_hidden, hops, bias=False, rng=gen)

    def forward(self, h: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Pool the word states.

        Parameters
        ----------
        h : generativeaikit.neural.Tensor
            ``(B, S, d_model)`` word states.

        Returns
        -------
        embedding : generativeaikit.neural.Tensor
            ``(B, hops, d_model)`` sentence matrix ``M``.
        weights : generativeaikit.neural.Tensor
            ``(B, hops, S)`` attention ``A``; each row sums to one.
        """
        a = nn.softmax(self.w2(nn.tanh(self.w1(h))).transpose(0, 2, 1))
        return a @ h, a


def redundancy_penalty(weights: nn.Tensor) -> nn.Tensor:
    """The mean over the batch of ``||A A^T - I||_F^2``.

    It is zero when every hop puts all its weight on one word and no two hops share a word,
    and ``r(r - 1)`` when all ``r`` hops pick the same word.

    Parameters
    ----------
    weights : generativeaikit.neural.Tensor
        ``(B, r, S)`` attention, the second output of :class:`StructuredSelfAttention`.

    Returns
    -------
    generativeaikit.neural.Tensor
        The scalar penalty, to be added to a loss.

    References
    ----------
    Z. Lin et al., "A structured self-attentive sentence embedding", *ICLR*, 2017, eq. 8.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> same = np.tile(np.eye(4)[:1], (3, 1))[None]
    >>> float(redundancy_penalty(nn.Tensor(same)).data)
    6.0
    """
    eye: Array = np.eye(weights.shape[1])
    gram = weights @ weights.transpose(0, 2, 1) - eye
    return (gram * gram).sum(axis=(1, 2)).mean()
