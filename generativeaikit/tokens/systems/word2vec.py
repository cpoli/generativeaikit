"""word2vec (Mikolov et al., 2013): skip-gram with negative sampling.

Each word gets an input vector :math:`v_w` and an output vector
:math:`u_c`. For every word and each context word within the window, the
model raises :math:`\\sigma(v_w \\cdot u_c)` and lowers it for :math:`K`
words drawn from the smoothed unigram distribution :math:`P_n(c) \\propto
\\#(c)^{3/4}`:

.. math::

   \\ell(w, c) = -\\log \\sigma(v_w \\cdot u_c)
   - \\sum_{k=1}^{K} \\log \\sigma(-v_w \\cdot u_{c_k}),
   \\qquad c_k \\sim P_n.

Levy and Goldberg (2014) showed that the optimum factorises the shifted
PMI matrix, :math:`v_w \\cdot u_c = \\operatorname{PMI}(w, c) - \\log K`, which
links this model to :mod:`~generativeaikit.tokens.systems.distributional`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.tokens.core.base import Embeddings, Vocab
from generativeaikit.tokens.utils.sgns import train_sgns

__all__ = ["train_word2vec"]


def train_word2vec(
    tokens: Sequence[str],
    vocab: Vocab,
    dim: int = 24,
    window: int = 2,
    negatives: int = 5,
    epochs: int = 3,
    lr: float = 0.05,
    batch: int = 256,
    subsample: float = 1e-3,
    seed: int = DEFAULT_SEED,
) -> Embeddings:
    """Train skip-gram negative-sampling word vectors; out-of-vocabulary tokens are dropped.

    Parameters
    ----------
    tokens
        Training words in text order.
    vocab
        The words to learn vectors for.
    dim
        Vector dimension.
    window
        Context radius.
    negatives
        Negatives per positive pair (``K``).
    epochs
        Passes over the data.
    lr
        Initial learning rate, decayed linearly to zero.
    batch
        Pairs per update.
    subsample
        Frequent-word subsampling threshold ``t`` (0 disables it).
    seed
        Seed of initialisation, subsampling, shuffling and negatives.

    Returns
    -------
    generativeaikit.tokens.core.base.Embeddings
        The input vectors, with the mean loss per pair of each epoch.

    References
    ----------
    T. Mikolov, I. Sutskever, K. Chen, G. Corrado and J. Dean, "Distributed
    representations of words and phrases and their compositionality",
    *NeurIPS* 2013, 3111-3119.

    Examples
    --------
    >>> from generativeaikit.tokens import build_vocab
    >>> toks = "the cat sat on the mat the dog sat on the rug".split() * 30
    >>> e = train_word2vec(toks, build_vocab(toks), dim=8, epochs=5, batch=16, subsample=0.0)
    >>> e.dim, bool(e.losses[-1] < e.losses[0])
    (8, True)
    """
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    V = len(vocab)
    W, losses = train_sgns(
        vocab.encode(tokens),
        [[w] for w in range(V)],
        V,
        dim,
        window,
        negatives,
        epochs,
        lr,
        batch,
        subsample,
        rng,
    )
    return Embeddings(vocab.words, W, losses)
