"""Vector-quantised autoencoders: VQ-VAE and its two-level hierarchy (VQ-VAE-2).

The encoder output :math:`z_e(x)` snaps to its nearest codebook vector :math:`e_k`, and the
decoder reconstructs from :math:`z_q = e_k`. Quantisation has no gradient, so the
straight-through estimator copies :math:`\\partial L / \\partial z_q` to :math:`z_e`, while two
extra terms train the codebook and keep the encoder committed to it:

.. math::

    L = \\log p(x \\mid z_q) + \\lVert \\operatorname{sg}[z_e] - e \\rVert^2
        + \\beta \\lVert z_e - \\operatorname{sg}[e] \\rVert^2.

The public surface is small so other subpackages can reuse it: :meth:`VQVAE.encode`
returns integer codes, :meth:`VQVAE.decode` maps codes back to data, and
:attr:`VQVAE.code_shape` tells a prior how many codes of which vocabulary to model.

References
----------
van den Oord, A., Vinyals, O. and Kavukcuoglu, K. (2017). Neural discrete representation
learning. *NeurIPS*. arXiv:1711.00937

Razavi, A., van den Oord, A. and Vinyals, O. (2019). Generating diverse high-fidelity
images with VQ-VAE-2. *NeurIPS*. arXiv:1906.00446

Bengio, Y., Léonard, N. and Courville, A. (2013). Estimating or propagating gradients
through stochastic neurons for conditional computation. arXiv:1308.3432
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ... import _validation
from ... import neural as nn
from ...constants import DEFAULT_SEED
from ..core.base import FloatArray, IntArray, VQTraining
from ..utils.losses import squared_error

__all__ = [
    "HierarchicalVQVAE",
    "VQVAE",
    "VectorQuantizer",
    "codebook_perplexity",
    "straight_through",
    "train_vqvae",
]


def straight_through(z_e: nn.Tensor, z_q: nn.Tensor) -> nn.Tensor:
    """The value of ``z_q`` with the gradient of ``z_e``: :math:`z_e + \\mathrm{sg}[z_q - z_e]`.

    Parameters
    ----------
    z_e : Tensor
        The encoder output, which receives the gradient.
    z_q : Tensor
        The quantized values, same shape.

    Returns
    -------
    Tensor
        Equal to ``z_q`` in value, same shape.

    Examples
    --------
    >>> import numpy as np
    >>> z_e = nn.Tensor(np.array([0.2, 0.9]), requires_grad=True)
    >>> out = straight_through(z_e, nn.Tensor(np.array([0.0, 1.0])))
    >>> (out * np.array([3.0, 4.0])).sum().backward()
    >>> out.data.tolist(), z_e.grad.tolist()
    ([0.0, 1.0], [3.0, 4.0])
    """
    out: nn.Tensor = z_e + nn.Tensor(z_q.data - z_e.data)
    return out


def codebook_perplexity(codes: IntArray, codebook_size: int) -> float:
    """:math:`\\exp` of the entropy of the code histogram: the effective number of codes used.

    Parameters
    ----------
    codes : numpy.ndarray
        Integer codes in ``[0, codebook_size)``, of any shape.
    codebook_size : int
        ``K``, the number of codes available.

    Returns
    -------
    float
        From 1 (a single code is used) to ``codebook_size`` (all used equally).

    Examples
    --------
    >>> import numpy as np
    >>> codebook_perplexity(np.array([0, 1, 2, 3]), 8), codebook_perplexity(np.zeros(5, int), 8)
    (4.0, 1.0)
    """
    _validation.integer(codebook_size, "codebook_size", minimum=1)
    p = np.bincount(np.asarray(codes).ravel(), minlength=codebook_size) / np.size(codes)
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


class VectorQuantizer(nn.Module):
    """A codebook of ``codebook_size`` vectors of length ``dim``, trained by the VQ losses.

    Parameters
    ----------
    codebook_size : int
        ``K``, the number of codes.
    dim : int
        ``D``, the length of each code vector.
    beta : float
        The commitment weight; van den Oord et al. use 0.25.
    rng : int or numpy.random.Generator
        The seed of the initial code vectors.

    Examples
    --------
    >>> import numpy as np
    >>> vq = VectorQuantizer(4, 2, rng=0)
    >>> z_q, codes, loss = vq(nn.Tensor(vq.codebook.weight.data[[2, 0]] + 0.01))
    >>> codes.tolist(), bool(loss.item() < 1e-3)
    ([2, 0], True)
    """

    def __init__(
        self,
        codebook_size: int,
        dim: int,
        beta: float = 0.25,
        rng: int | np.random.Generator = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        _validation.integer(codebook_size, "codebook_size", minimum=1)
        _validation.integer(dim, "dim", minimum=1)
        _validation.positive(beta, "beta")
        self.beta = float(beta)
        self.codebook_size = codebook_size
        self.codebook = nn.Embedding(codebook_size, dim, rng=rng, std=1.0)

    def nearest(self, z: FloatArray) -> IntArray:
        """Find the closest code vector to each row, in Euclidean distance.

        Parameters
        ----------
        z : numpy.ndarray
            ``(m, D)`` encodings.

        Returns
        -------
        numpy.ndarray
            ``(m,)`` indices into the codebook.
        """
        e = self.codebook.weight.data
        d2 = (z**2).sum(axis=1, keepdims=True) - 2 * z @ e.T + (e**2).sum(axis=1)
        out: IntArray = d2.argmin(axis=1).astype(np.int64)
        return out

    def forward(self, z_e: nn.Tensor) -> tuple[nn.Tensor, IntArray, nn.Tensor]:
        """Replace each encoding by its nearest code vector.

        Parameters
        ----------
        z_e : Tensor
            ``(m, D)`` encodings.

        Returns
        -------
        z_q : Tensor
            ``(m, D)`` code vectors, with straight-through gradients to ``z_e``.
        codes : numpy.ndarray
            ``(m,)`` the index of each code vector.
        loss : Tensor
            A scalar: the codebook term plus ``beta`` times the commitment term,
            averaged over the rows.
        """
        codes = self.nearest(z_e.data)
        e = self.codebook(codes)
        codebook_term = squared_error(e, z_e.data)
        commitment = squared_error(z_e, e.data)
        loss: nn.Tensor = (codebook_term + self.beta * commitment).mean()
        return straight_through(z_e, e), codes, loss


def _check_images(x: FloatArray, data_dim: int) -> None:
    _validation.array(x, "x", shape=(None, data_dim), kind="f")


class VQVAE(nn.Module):
    """A VQ-VAE with MLP encoder and decoder and ``n_latents`` codes per input.

    Parameters
    ----------
    data_dim : int
        The flattened input size.
    n_latents : int
        The number of code positions per input (a 2x2 grid for an 8x8 image is 4).
    codebook_size : int
        ``K``, the number of code vectors.
    code_dim : int
        ``D``, the length of each code vector.
    hidden : sequence of int
        Encoder hidden widths; the decoder uses them reversed.
    beta : float
        The commitment weight.
    rng : int or numpy.random.Generator
        The seed of the initial weights.

    Examples
    --------
    >>> import numpy as np
    >>> vq = VQVAE(16, n_latents=2, codebook_size=8, rng=0)
    >>> codes = vq.encode(np.zeros((3, 16)))
    >>> codes.shape, vq.decode(codes).shape, vq.code_shape
    ((3, 2), (3, 16), (2, 8))
    """

    def __init__(
        self,
        data_dim: int,
        n_latents: int = 4,
        codebook_size: int = 16,
        code_dim: int = 4,
        hidden: Sequence[int] = (32,),
        beta: float = 0.25,
        rng: int | np.random.Generator = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        _validation.integer(data_dim, "data_dim", minimum=1)
        _validation.integer(n_latents, "n_latents", minimum=1)
        gen = np.random.default_rng(rng)
        self.data_dim = data_dim
        self.n_latents = n_latents
        self.code_dim = code_dim
        width = n_latents * code_dim
        self.encoder = nn.MLP([data_dim, *hidden, width], activation="relu", rng=gen)
        self.quantizer = VectorQuantizer(codebook_size, code_dim, beta, rng=gen)
        self.decoder = nn.MLP([width, *reversed(hidden), data_dim], activation="relu", rng=gen)

    @property
    def code_shape(self) -> tuple[int, int]:
        """The codes per input and the values each can take, ``(n_latents, codebook_size)``.

        Pass it to :func:`~generativeaikit.autoencoders.code_prior` to build a matching
        prior.
        """
        return self.n_latents, self.quantizer.codebook_size

    def _rows(self, z: nn.Tensor) -> nn.Tensor:
        return nn.reshape(z, (-1, self.code_dim))

    def losses(self, x: FloatArray) -> tuple[nn.Tensor, nn.Tensor, list[IntArray]]:
        """The training losses and the codes of a batch.

        Parameters
        ----------
        x : numpy.ndarray
            ``(n, data_dim)`` inputs.

        Returns
        -------
        loss : Tensor
            A scalar: the reconstruction term plus the VQ loss summed over the
            code positions.
        reconstruction : Tensor
            A scalar: the reconstruction error summed over the pixels, averaged
            over the rows.
        codes : list of numpy.ndarray
            One ``(n, n_latents)`` array, for the single level.
        """
        _check_images(x, self.data_dim)
        z_q, codes, vq_loss = self.quantizer(self._rows(self.encoder(nn.Tensor(x))))
        out = self.decoder(nn.reshape(z_q, (len(x), -1)))
        rec = squared_error(out, x).mean()
        return rec + vq_loss * self.n_latents, rec, [codes.reshape(len(x), -1)]

    def encode(self, x: FloatArray) -> IntArray:
        """Compress each input to its discrete codes.

        Parameters
        ----------
        x : numpy.ndarray
            ``(n, data_dim)`` inputs.

        Returns
        -------
        numpy.ndarray
            ``(n, n_latents)`` integer codes in ``[0, codebook_size)``.
        """
        _check_images(x, self.data_dim)
        with nn.no_grad():
            z = self.encoder(nn.Tensor(x)).data
        return self.quantizer.nearest(z.reshape(-1, self.code_dim)).reshape(len(x), -1)

    def decode(self, codes: IntArray) -> FloatArray:
        """Rebuild inputs from their codes.

        Parameters
        ----------
        codes : numpy.ndarray
            ``(n, n_latents)`` integer codes, from :meth:`encode` or a prior.

        Returns
        -------
        numpy.ndarray
            ``(n, data_dim)`` reconstructions.
        """
        _validation.array(codes, "codes", shape=(None, self.n_latents), kind="iu")
        e = self.quantizer.codebook.weight.data[codes].reshape(len(codes), -1)
        with nn.no_grad():
            out: FloatArray = self.decoder(nn.Tensor(e)).data
        return out

    def reconstruct(self, x: FloatArray) -> FloatArray:
        """Encode the inputs and decode them again: ``decode(encode(x))``.

        Parameters
        ----------
        x : numpy.ndarray
            ``(n, data_dim)`` inputs.

        Returns
        -------
        numpy.ndarray
            ``(n, data_dim)`` reconstructions.
        """
        return self.decode(self.encode(x))


class HierarchicalVQVAE(nn.Module):
    """A two-level VQ-VAE (Razavi et al. 2019): top codes for global shape, bottom for detail.

    The bottom encoder maps the input to features ``h``; the top encoder maps ``h`` to
    ``n_top`` top codes. The bottom codes quantise ``h`` concatenated with the decoded top
    codes, so they only store what the top level lacks, and the decoder reads both. A
    prior models the codes as one sequence, top first: see :attr:`code_shape`.

    Parameters
    ----------
    data_dim : int
        The flattened input size.
    n_top, n_bottom : int
        Code positions per input at each level.
    codebook_size : int
        The number of code vectors in each of the two codebooks.
    code_dim : int
        The length of each code vector.
    hidden : int
        The width of the bottom features ``h``.
    beta : float
        The commitment weight.
    rng : int or numpy.random.Generator
        The seed of the initial weights.

    Examples
    --------
    >>> import numpy as np
    >>> vq = HierarchicalVQVAE(16, n_top=1, n_bottom=4, codebook_size=8, rng=0)
    >>> codes = vq.encode(np.zeros((3, 16)))
    >>> codes.shape, vq.decode(codes).shape, vq.code_shape
    ((3, 5), (3, 16), (5, 8))
    """

    def __init__(
        self,
        data_dim: int,
        n_top: int = 1,
        n_bottom: int = 4,
        codebook_size: int = 16,
        code_dim: int = 4,
        hidden: int = 32,
        beta: float = 0.25,
        rng: int | np.random.Generator = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        _validation.integer(data_dim, "data_dim", minimum=1)
        _validation.integer(n_top, "n_top", minimum=1)
        _validation.integer(n_bottom, "n_bottom", minimum=1)
        gen = np.random.default_rng(rng)
        self.data_dim, self.n_top, self.n_bottom, self.code_dim = (
            data_dim,
            n_top,
            n_bottom,
            code_dim,
        )
        top_w, bottom_w = n_top * code_dim, n_bottom * code_dim
        self.encoder = nn.MLP([data_dim, hidden], activation="relu", rng=gen)
        self.top_encoder = nn.MLP([hidden, hidden, top_w], activation="relu", rng=gen)
        self.top_decoder = nn.MLP([top_w, hidden], activation="relu", rng=gen)
        self.bottom_encoder = nn.Linear(2 * hidden, bottom_w, rng=gen)
        self.top_quantizer = VectorQuantizer(codebook_size, code_dim, beta, rng=gen)
        self.bottom_quantizer = VectorQuantizer(codebook_size, code_dim, beta, rng=gen)
        self.decoder = nn.MLP([bottom_w + hidden, hidden, data_dim], activation="relu", rng=gen)

    @property
    def code_shape(self) -> tuple[int, int]:
        """The codes per input and the values each can take, ``(n_top + n_bottom, codebook_size)``.

        The first ``n_top`` columns of the codes are the top level. Pass the shape to
        :func:`~generativeaikit.autoencoders.code_prior` to build a matching prior.
        """
        return self.n_top + self.n_bottom, self.top_quantizer.codebook_size

    def _decode(self, q_top: nn.Tensor, q_bottom: nn.Tensor, n: int) -> nn.Tensor:
        cond = nn.relu(self.top_decoder(nn.reshape(q_top, (n, -1))))
        out: nn.Tensor = self.decoder(nn.concat([nn.reshape(q_bottom, (n, -1)), cond], axis=-1))
        return out

    def losses(self, x: FloatArray) -> tuple[nn.Tensor, nn.Tensor, list[IntArray]]:
        """The training losses and the codes of a batch.

        Parameters
        ----------
        x : numpy.ndarray
            ``(n, data_dim)`` inputs.

        Returns
        -------
        loss : Tensor
            A scalar: the reconstruction term plus the VQ losses of both levels,
            summed over the code positions.
        reconstruction : Tensor
            A scalar: the reconstruction error summed over the pixels, averaged
            over the rows.
        codes : list of numpy.ndarray
            The ``(n, n_top)`` top codes, then the ``(n, n_bottom)`` bottom
            codes.
        """
        _check_images(x, self.data_dim)
        n = len(x)
        h = nn.relu(self.encoder(nn.Tensor(x)))
        z_top = nn.reshape(self.top_encoder(h), (-1, self.code_dim))
        q_top, top_codes, top_loss = self.top_quantizer(z_top)
        cond = nn.relu(self.top_decoder(nn.reshape(q_top, (n, -1))))
        z_bottom = nn.reshape(
            self.bottom_encoder(nn.concat([h, cond], axis=-1)), (-1, self.code_dim)
        )
        q_bottom, bottom_codes, bottom_loss = self.bottom_quantizer(z_bottom)
        out = self.decoder(nn.concat([nn.reshape(q_bottom, (n, -1)), cond], axis=-1))
        rec = squared_error(out, x).mean()
        vq = top_loss * self.n_top + bottom_loss * self.n_bottom
        return rec + vq, rec, [top_codes.reshape(n, -1), bottom_codes.reshape(n, -1)]

    def encode(self, x: FloatArray) -> IntArray:
        """Compress each input to its discrete codes, both levels in one array.

        Parameters
        ----------
        x : numpy.ndarray
            ``(n, data_dim)`` inputs.

        Returns
        -------
        numpy.ndarray
            ``(n, n_top + n_bottom)`` integer codes, top level first.
        """
        with nn.no_grad():
            _, _, (top, bottom) = self.losses(x)
        return np.concatenate([top, bottom], axis=1)

    def decode(self, codes: IntArray) -> FloatArray:
        """Rebuild inputs from the codes of both levels.

        Parameters
        ----------
        codes : numpy.ndarray
            ``(n, n_top + n_bottom)`` integer codes, top level first.

        Returns
        -------
        numpy.ndarray
            ``(n, data_dim)`` reconstructions.
        """
        _validation.array(codes, "codes", shape=(None, self.n_top + self.n_bottom), kind="iu")
        top = self.top_quantizer.codebook.weight.data[codes[:, : self.n_top]]
        bottom = self.bottom_quantizer.codebook.weight.data[codes[:, self.n_top :]]
        with nn.no_grad():
            out: FloatArray = self._decode(nn.Tensor(top), nn.Tensor(bottom), len(codes)).data
        return out

    def decode_top_only(self, top_codes: IntArray) -> FloatArray:
        """Decode with the bottom level set to zero, to show what the top codes carry alone.

        Parameters
        ----------
        top_codes : numpy.ndarray
            ``(n, n_top)`` integer codes of the top level.

        Returns
        -------
        numpy.ndarray
            ``(n, data_dim)`` reconstructions.
        """
        _validation.array(top_codes, "top_codes", shape=(None, self.n_top), kind="iu")
        top = self.top_quantizer.codebook.weight.data[top_codes]
        bottom = np.zeros((len(top_codes), self.n_bottom * self.code_dim))
        with nn.no_grad():
            out: FloatArray = self._decode(nn.Tensor(top), nn.Tensor(bottom), len(top_codes)).data
        return out

    def reconstruct(self, x: FloatArray) -> FloatArray:
        """Encode the inputs and decode them again: ``decode(encode(x))``.

        Parameters
        ----------
        x : numpy.ndarray
            ``(n, data_dim)`` inputs.

        Returns
        -------
        numpy.ndarray
            ``(n, data_dim)`` reconstructions.
        """
        return self.decode(self.encode(x))


def train_vqvae(
    model: VQVAE | HierarchicalVQVAE,
    data: FloatArray,
    steps: int,
    lr: float = 3e-3,
    batch_size: int = 32,
    seed: int = DEFAULT_SEED,
) -> VQTraining:
    """Train a :class:`VQVAE` or :class:`HierarchicalVQVAE` with Adam.

    Parameters
    ----------
    model : VQVAE or HierarchicalVQVAE
        Updated in place.
    data : numpy.ndarray
        ``(n, data_dim)`` training inputs.
    steps : int
        Adam steps.
    lr : float
        The Adam learning rate.
    batch_size : int
        Minibatch size (sampled with replacement).
    seed : int
        The seed of the minibatches.

    Returns
    -------
    VQTraining
        ``perplexity`` is that of the (bottom-level) codes of each minibatch.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.default_rng(0).random((32, 16))
    >>> r = train_vqvae(VQVAE(16, n_latents=2, codebook_size=8, rng=0), x, steps=20)
    >>> r.usage.shape, int(r.usage.sum())
    ((1, 8), 64)
    """
    _validation.array(data, "data", ndim=2, kind="f")
    _validation.integer(steps, "steps", minimum=1)
    _validation.positive(lr, "lr")
    _validation.integer(batch_size, "batch_size", minimum=1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    opt = nn.Adam(model.parameters(), lr=lr)
    curves = np.empty((3, steps))
    size = model.code_shape[1]
    for step in range(steps):
        batch = data[rng.integers(0, len(data), size=batch_size)]
        opt.zero_grad()
        loss, rec, codes = model.losses(batch)
        loss.backward()
        opt.step()
        curves[:, step] = (loss.item(), rec.item(), codebook_perplexity(codes[-1], size))
    with nn.no_grad():
        levels = model.losses(data)[2]
    usage = np.stack([np.bincount(c.ravel(), minlength=size) for c in levels]).astype(np.int64)
    return VQTraining(losses=curves[0], reconstruction=curves[1], perplexity=curves[2], usage=usage)
