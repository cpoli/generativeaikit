"""An autoregressive prior over VQ-VAE codes, the second stage of VQ-VAE and VQ-VAE-2.

A VQ-VAE trained with a uniform prior has a large gap between its codes and the prior;
fitting :math:`p(c_1, \\dots, c_L) = \\prod_t p(c_t \\mid c_{<t})` with a small transformer and
decoding its samples gives a generative model. Van den Oord et al. used a PixelCNN, Razavi
et al. one per level with the bottom conditioned on the top; here one
:class:`~generativeaikit.neural.TinyGPT` reads the codes as a sequence after a start symbol, top
codes first, which is the same factorisation.

References
----------
van den Oord, A., Vinyals, O. and Kavukcuoglu, K. (2017). Neural discrete representation
learning. *NeurIPS*, section 4. arXiv:1711.00937

Razavi, A., van den Oord, A. and Vinyals, O. (2019). Generating diverse high-fidelity
images with VQ-VAE-2. *NeurIPS*, section 3.3. arXiv:1906.00446
"""

from __future__ import annotations

import numpy as np

from ... import _validation
from ... import neural as nn
from ...constants import DEFAULT_SEED
from ..core.base import FloatArray, IntArray, PriorTraining

__all__ = ["code_log_likelihood", "code_prior", "sample_codes", "train_code_prior"]


def code_prior(
    code_shape: tuple[int, int],
    d_model: int = 32,
    n_layers: int = 2,
    n_heads: int = 2,
    seed: int = DEFAULT_SEED,
) -> nn.TinyGPT:
    """A :class:`~generativeaikit.neural.TinyGPT` sized for codes of shape ``(L, K)``.

    The vocabulary is ``K + 1``: the codes and a start symbol ``K``; the context is ``L``.

    Examples
    --------
    >>> code_prior((5, 16), seed=0).config.vocab
    17
    """
    length, size = code_shape
    _validation.integer(length, "length", minimum=1)
    _validation.integer(size, "codebook_size", minimum=1)
    return nn.TinyGPT(size + 1, d_model, n_layers, n_heads, length, seed=seed)


def _check(prior: nn.TinyGPT, codes: IntArray) -> None:
    _validation.array(codes, "codes", shape=(None, prior.config.context), kind="iu")
    if codes.size and (np.min(codes) < 0 or np.max(codes) >= prior.config.vocab - 1):
        raise ValueError(f"codes must lie in [0, {prior.config.vocab - 1})")


def _inputs(prior: nn.TinyGPT, codes: IntArray) -> IntArray:
    start = np.full((len(codes), 1), prior.config.vocab - 1, dtype=np.int64)
    return np.concatenate([start, codes[:, :-1]], axis=1)


def _code_logits(prior: nn.TinyGPT, codes: IntArray) -> nn.Tensor:
    """Next-code logits ``(n, L, K)``: the start symbol is never a target, so it is dropped."""
    size = prior.config.vocab - 1
    logits: nn.Tensor = prior(_inputs(prior, codes))
    return logits[:, :, :size]


def code_log_likelihood(prior: nn.TinyGPT, codes: IntArray) -> FloatArray:
    """:math:`\\log p(c)` in nats for each row of ``codes`` ``(n, L)``.

    Examples
    --------
    >>> import numpy as np
    >>> ll = code_log_likelihood(code_prior((3, 4), seed=0), np.zeros((2, 3), dtype=int))
    >>> ll.shape, bool(np.all(ll < 0))
    ((2,), True)
    """
    _check(prior, codes)
    with nn.no_grad():
        logp = nn.log_softmax(_code_logits(prior, codes), axis=-1).data
    out: FloatArray = np.take_along_axis(logp, codes[..., None], axis=-1)[..., 0].sum(axis=1)
    return out


def train_code_prior(
    prior: nn.TinyGPT,
    codes: IntArray,
    steps: int,
    lr: float = 3e-3,
    batch_size: int = 32,
    seed: int = DEFAULT_SEED,
) -> PriorTraining:
    """Fit ``prior`` to the codes of a trained VQ-VAE by maximum likelihood (Adam).

    Parameters
    ----------
    prior : generativeaikit.neural.TinyGPT
        From :func:`code_prior`; updated in place.
    codes : numpy.ndarray
        ``(n, L)`` codes, e.g. from :meth:`~generativeaikit.autoencoders.VQVAE.encode`.
    steps, lr, batch_size, seed
        Adam steps, learning rate, minibatch size (with replacement) and seed.

    Returns
    -------
    PriorTraining

    Examples
    --------
    >>> import numpy as np
    >>> codes = np.tile([[1, 2, 3]], (8, 1))
    >>> r = train_code_prior(code_prior((3, 4), seed=0), codes, steps=60, lr=1e-2)
    >>> bool(r.nll < 0.5)
    True
    """
    _check(prior, codes)
    _validation.integer(steps, "steps", minimum=1)
    _validation.positive(lr, "lr")
    _validation.integer(batch_size, "batch_size", minimum=1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    opt = nn.Adam(prior.parameters(), lr=lr)
    losses = np.empty(steps)
    for step in range(steps):
        batch = codes[rng.integers(0, len(codes), size=batch_size)]
        opt.zero_grad()
        logits = _code_logits(prior, batch)
        loss = nn.cross_entropy(nn.reshape(logits, (-1, logits.shape[-1])), batch.ravel())
        loss.backward()
        opt.step()
        losses[step] = loss.item()
    nll = float(-code_log_likelihood(prior, codes).mean())
    return PriorTraining(losses=losses, nll=nll)


def sample_codes(
    prior: nn.TinyGPT, n: int, temperature: float = 1.0, seed: int = DEFAULT_SEED
) -> IntArray:
    """Draw ``n`` code sequences ``(n, L)`` ancestrally, all rows at once.

    The start symbol is never sampled. Pass the result to
    :meth:`~generativeaikit.autoencoders.VQVAE.decode`.

    Examples
    --------
    >>> code_prior((3, 4), seed=0).config.context, sample_codes(code_prior((3, 4)), 5).shape
    (3, (5, 3))
    """
    _validation.integer(n, "n", minimum=1)
    _validation.positive(temperature, "temperature")
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    length, size = prior.config.context, prior.config.vocab - 1
    seq = np.full((n, 1), size, dtype=np.int64)
    with nn.no_grad():
        for _ in range(length):
            logits = prior(seq).data[:, -1, :size] / temperature  # never the start symbol
            p = np.exp(logits - logits.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            draw = (p.cumsum(axis=1) < rng.random((n, 1))).sum(axis=1)
            seq = np.concatenate([seq, np.minimum(draw, size - 1)[:, None]], axis=1)
    out: IntArray = seq[:, 1:]
    return out
