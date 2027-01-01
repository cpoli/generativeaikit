"""A sentence VAE with GRU encoder and decoder, and the posterior collapse it suffers.

Bowman et al. (2016) found that a VAE whose decoder is a strong autoregressive language
model learns to ignore its code: the KL term falls to zero and :math:`q(z \\mid x)` copies
the prior, because the decoder can predict each word from the previous ones. Two remedies
keep the code in use: anneal the KL weight from 0 to 1, and drop decoder input words so the
decoder must rely on :math:`z`.

References
----------
Bowman, S. R., Vilnis, L., Vinyals, O., Dai, A. M., Jozefowicz, R. and Bengio, S. (2016).
Generating sentences from a continuous space. *CoNLL*. arXiv:1511.06349
"""

from __future__ import annotations

import numpy as np

from ... import _validation
from ... import neural as nn
from ...constants import DEFAULT_SEED
from ..core.base import FloatArray, IntArray, VAETraining
from ..utils.losses import gaussian_kl
from .vae import kl_annealing, reparameterize

__all__ = ["TextVAE", "train_text_vae"]

_PAD = 0


class TextVAE(nn.Module):
    """A GRU-to-GRU sentence VAE (Bowman et al. 2016, figure 1).

    The encoder reads the sentence and maps its last state to the mean and log-variance of
    :math:`q(z \\mid x)`. The decoder starts from :math:`h_0 = \\tanh(A z)` and, at each step,
    reads the previous word together with :math:`z`.

    Parameters
    ----------
    vocab_size : int
        The number of token ids; id 0 is padding (and the dropped-word symbol).
    latent_dim : int
        The width of the code :math:`z`.
    embed_dim : int
        The width of the word embeddings.
    hidden_dim : int
        The width of the GRU states.
    rng : int or numpy.random.Generator
        The seed of the initial weights.

    Examples
    --------
    >>> import numpy as np
    >>> vae = TextVAE(10, rng=0)
    >>> tokens = np.array([[1, 5, 6, 2, 0]])
    >>> rec, kl = vae.terms(tokens, np.zeros((1, 4)))
    >>> rec.data.shape, kl.data.shape
    ((1,), (1,))
    """

    def __init__(
        self,
        vocab_size: int,
        latent_dim: int = 4,
        embed_dim: int = 16,
        hidden_dim: int = 32,
        rng: int | np.random.Generator = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        _validation.integer(vocab_size, "vocab_size", minimum=3)
        _validation.integer(latent_dim, "latent_dim", minimum=1)
        gen = np.random.default_rng(rng)
        self.latent_dim = latent_dim
        self.embed = nn.Embedding(vocab_size, embed_dim, rng=gen, std=0.3)
        self.encoder = nn.GRUCell(embed_dim, hidden_dim, rng=gen)
        self.to_latent = nn.Linear(hidden_dim, 2 * latent_dim, rng=gen)
        self.to_state = nn.Linear(latent_dim, hidden_dim, rng=gen)
        self.decoder = nn.GRUCell(embed_dim + latent_dim, hidden_dim, rng=gen)
        self.readout = nn.Linear(hidden_dim, vocab_size, rng=gen)

    def encode(self, tokens: IntArray) -> tuple[nn.Tensor, nn.Tensor]:
        """The mean and log-variance of :math:`q(z \\mid x)` for each sentence.

        Parameters
        ----------
        tokens : numpy.ndarray
            ``(n, T)`` token ids; padding is skipped and does not change the
            result.

        Returns
        -------
        mean : Tensor
            ``(n, latent_dim)`` posterior means.
        log_var : Tensor
            ``(n, latent_dim)`` posterior log-variances.
        """
        h = None
        for t in range(tokens.shape[1]):
            new = self.encoder(self.embed(tokens[:, t]), h)
            keep = (tokens[:, t] != _PAD)[:, None]
            h = new if h is None else nn.where(keep, new, h)
        assert h is not None
        out = self.to_latent(h)
        k = self.latent_dim
        return out[:, :k], out[:, k:]

    def decode_log_probs(self, z: nn.Tensor, inputs: IntArray) -> nn.Tensor:
        """Next-word log-probabilities given the code and the previous words.

        Parameters
        ----------
        z : Tensor
            ``(n, latent_dim)`` codes.
        inputs : numpy.ndarray
            ``(n, T)`` ids of the previous words, the start symbol first.

        Returns
        -------
        Tensor
            ``(n, T, vocab_size)`` log-probabilities in nats of the word after
            each input.
        """
        h = nn.tanh(self.to_state(z))
        steps = []
        for t in range(inputs.shape[1]):
            h = self.decoder(nn.concat([self.embed(inputs[:, t]), z], axis=-1), h)
            steps.append(nn.log_softmax(self.readout(h), axis=-1))
        return nn.stack(steps, axis=1)

    def terms(
        self, tokens: IntArray, eps: FloatArray, word_dropout: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> tuple[nn.Tensor, nn.Tensor]:  # fmt: skip
        """The two terms of each sentence's evidence lower bound.

        Parameters
        ----------
        tokens : numpy.ndarray
            ``(n, T)`` token ids: start symbol, words, end symbol, padding.
        eps : numpy.ndarray
            ``(n, latent_dim)`` standard normal noise for the reparameterised
            draw of :math:`z`.
        word_dropout : float
            The probability of replacing each decoder input word by padding; the
            start symbol is always kept.
        rng : numpy.random.Generator, optional
            The source of the word dropout; an unseeded generator by default.

        Returns
        -------
        log_likelihood : Tensor
            ``(n,)`` :math:`\\log p(x \\mid z)` in nats, padding excluded.
        kl : Tensor
            ``(n,)`` the divergence of :math:`q(z \\mid x)` from the prior, in
            nats.
        """
        mean, log_var = self.encode(tokens)
        z = reparameterize(mean, log_var, eps)
        inputs = tokens[:, :-1].copy()
        if word_dropout > 0:
            gen = rng if rng is not None else np.random.default_rng()
            drop = (gen.random(inputs.shape) < word_dropout) & (np.arange(inputs.shape[1]) > 0)
            inputs[drop] = _PAD
        targets = tokens[:, 1:]
        onehot = np.eye(self.readout.weight.data.shape[1])[targets] * (targets != _PAD)[..., None]
        rec: nn.Tensor = (self.decode_log_probs(z, inputs) * onehot).sum(axis=(1, 2))
        return rec, gaussian_kl(mean, log_var)

    def greedy(self, z: FloatArray, length: int, start: int = 1, end: int = 2) -> IntArray:
        """Decode each code by always taking the most likely next word.

        Parameters
        ----------
        z : numpy.ndarray
            ``(n, latent_dim)`` codes.
        length : int
            The number of tokens to generate.
        start : int
            The id of the start symbol.
        end : int
            The id of the end symbol.

        Returns
        -------
        numpy.ndarray
            ``(n, length)`` token ids without the start symbol; the end symbol
            is kept and followed by padding.
        """
        with nn.no_grad():
            code = nn.Tensor(z)
            h = nn.tanh(self.to_state(code))
            word = np.full(len(z), start)
            out = np.zeros((len(z), length), dtype=np.int64)
            done = np.zeros(len(z), dtype=bool)
            for t in range(length):
                h = self.decoder(nn.concat([self.embed(word), code], axis=-1), h)
                word = self.readout(h).data.argmax(axis=-1)
                out[:, t] = np.where(done, _PAD, word)
                done |= word == end
        return out


def train_text_vae(
    model: TextVAE,
    tokens: IntArray,
    steps: int,
    lr: float = 1e-2,
    batch_size: int = 32,
    warmup: int = 0,
    word_dropout: float = 0.0,
    seed: int = DEFAULT_SEED,
) -> VAETraining:
    """Train a :class:`TextVAE` with Adam, optionally with KL annealing and word dropout.

    Parameters
    ----------
    model : generativeaikit.autoencoders.systems.text_vae.TextVAE
        Updated in place.
    tokens : numpy.ndarray
        ``(n, T)`` token ids: start symbol, words, end symbol, padding (see
        :func:`~generativeaikit.autoencoders.topic_sentences`).
    steps : int
        Adam steps.
    lr : float
        The Adam learning rate.
    batch_size : int
        Minibatch size (sampled with replacement).
    warmup : int
        Steps of linear KL annealing (:func:`~generativeaikit.autoencoders.kl_annealing`); ``0``
        trains the plain ELBO from the start.
    word_dropout : float
        The probability of replacing each decoder input word (after the start symbol)
        by padding.
    seed : int
        The seed of the minibatches, the noise and the word dropout.

    Returns
    -------
    VAETraining
        ``reconstruction`` and ``kl`` are in nats per sentence.

    Examples
    --------
    >>> from generativeaikit.autoencoders.utils.data import topic_sentences
    >>> t = topic_sentences(16, seed=0)
    >>> r = train_text_vae(TextVAE(len(t.vocab), rng=0), t.tokens, steps=3, batch_size=4)
    >>> r.kl.shape
    (3,)
    """
    _validation.array(tokens, "tokens", ndim=2, kind="iu")
    _validation.integer(steps, "steps", minimum=1)
    _validation.positive(lr, "lr")
    _validation.integer(batch_size, "batch_size", minimum=1)
    _validation.integer(warmup, "warmup", minimum=0)
    _validation.probability(word_dropout, "word_dropout")
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    opt = nn.Adam(model.parameters(), lr=lr)
    curves = np.empty((4, steps))
    for step in range(steps):
        batch = tokens[rng.integers(0, len(tokens), size=batch_size)]
        beta = kl_annealing(step, warmup)
        opt.zero_grad()
        eps = rng.standard_normal((batch_size, model.latent_dim))
        rec, kl = model.terms(batch, eps, word_dropout, rng)
        loss = (kl * beta - rec).mean()
        loss.backward()
        opt.step()
        curves[:, step] = (loss.item(), -rec.data.mean(), kl.data.mean(), beta)
    return VAETraining(losses=curves[0], reconstruction=curves[1], kl=curves[2], beta=curves[3])
