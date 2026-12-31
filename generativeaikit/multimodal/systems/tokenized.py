"""Images as discrete tokens in a language model's sequence: DALL·E (Ramesh et al., 2021)
puts a caption before an image's VQ-VAE codes; Chameleon (Chameleon Team, 2024) fuses
both modalities into one vocabulary and one sequence, in either order."""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.autoencoders import VQVAE, train_vqvae
from generativeaikit.multimodal.core.base import FloatArray, ImageText, IntArray
from generativeaikit.multimodal.systems.pairs import BOS, CAPTION_WORDS, EOS, decode_captions

__all__ = [
    "ORDERS",
    "MixedModal",
    "fit_image_tokenizer",
    "train_mixed_modal",
]

ORDERS: tuple[str, ...] = ("text-image", "image-text")
"""The two sequence orders, a caption then its image (generation) or an image then its caption."""

_V = len(CAPTION_WORDS)


def fit_image_tokenizer(
    data: ImageText,
    codebook_size: int = 32,
    n_codes: int = 4,
    hidden: int = 64,
    steps: int = 2000,
    seed: int = 0,
) -> VQVAE:
    """Train a VQ-VAE that turns each image into a few discrete tokens.

    Parameters
    ----------
    data : ImageText
        The images. Every row is used; the ``train`` mask is ignored.
    codebook_size : int, default 32
        Number of distinct image tokens.
    n_codes : int, default 4
        Tokens per image.
    hidden : int, default 64
        Width of the encoder's and decoder's hidden layer.
    steps : int, default 2000
        Training steps.
    seed : int, default 0
        Seed of the initial weights and the batches.

    Returns
    -------
    VQVAE
        The trained tokenizer.

    Examples
    --------
    >>> from generativeaikit.multimodal import image_text
    >>> vq = fit_image_tokenizer(image_text(32, seed=0), codebook_size=8, steps=5)
    >>> vq.encode(image_text(3, seed=1).pixels).shape
    (3, 4)
    """
    vq = VQVAE(
        data.pixels.shape[1],
        n_latents=n_codes,
        codebook_size=codebook_size,
        code_dim=8,
        hidden=(hidden,),
        rng=seed,
    )
    train_vqvae(vq, data.pixels, steps=steps, lr=3e-3, seed=seed)
    return vq


class MixedModal:
    """One token sequence over caption words, image codes and two image sentinels.

    Ids ``0..21`` are caption words, ``22..22+K-1`` the VQ-VAE image codes, then
    ``<img>`` and ``</img>``. ``"text-image"`` is
    ``<bos> words <img> codes </img> <eos>`` and ``"image-text"`` is
    ``<bos> <img> codes </img> words <eos>``. Training on text-image alone is DALL·E's
    recipe; training one model on both orders is Chameleon's early fusion: the same
    weights caption images and draw captions.

    Parameters
    ----------
    tokenizer : VQVAE
        A trained image tokenizer.
    d_model : int, default 32
        Width of the ``generativeaikit.neural.TinyGPT`` over the mixed sequence.
    n_layers : int, default 2
        Number of blocks.
    n_heads : int, default 2
        Attention heads per block.
    seed : int, default 0
        Seed of the initial weights.

    References
    ----------
    Ramesh, A. et al. (2021). Zero-shot text-to-image generation. ICML 2021.
    Chameleon Team (2024). Chameleon: mixed-modal early-fusion foundation models.
    arXiv 2405.09818.

    Examples
    --------
    >>> from generativeaikit.multimodal import image_text
    >>> d = image_text(4, seed=0)
    >>> mm = MixedModal(fit_image_tokenizer(d, codebook_size=8, steps=2), d_model=8)
    >>> mm.sequences(d, "image-text").shape, mm.vocab
    ((4, 16), 32)
    """

    def __init__(
        self,
        tokenizer: VQVAE,
        d_model: int = 32,
        n_layers: int = 2,
        n_heads: int = 2,
        seed: int = 0,
    ) -> None:
        self.tokenizer = tokenizer
        self.n_codes, self.codebook_size = tokenizer.code_shape
        self.img = _V + self.codebook_size
        self.end_img = self.img + 1
        self.vocab = self.end_img + 1
        self.length = 1 + 8 + self.n_codes + 2 + 1
        self.lm = nn.TinyGPT(self.vocab, d_model, n_layers, n_heads, self.length - 1, seed=seed)

    @property
    def text_ids(self) -> IntArray:
        """Ids of the words that can appear in a caption.

        Returns
        -------
        numpy.ndarray
            The word ids, without the special tokens.
        """
        return np.arange(3, _V, dtype=np.int64)

    @property
    def image_ids(self) -> IntArray:
        """Ids of the image codes.

        Returns
        -------
        numpy.ndarray
            ``(codebook_size,)`` ids, just after the caption words.
        """
        return np.arange(_V, _V + self.codebook_size, dtype=np.int64)

    def image_tokens(self, images: FloatArray) -> IntArray:
        """Tokenize images.

        Parameters
        ----------
        images : numpy.ndarray
            ``(n, H, W, 3)`` images in ``[0, 1]``.

        Returns
        -------
        numpy.ndarray
            ``(n, n_codes)`` ids in the mixed vocabulary.
        """
        codes = self.tokenizer.encode(images.reshape(len(images), -1))
        return np.asarray(codes + _V, dtype=np.int64)

    def decode_images(self, ids: IntArray) -> FloatArray:
        """Turn image tokens back into images.

        Parameters
        ----------
        ids : numpy.ndarray
            ``(n, n_codes)`` image ids in the mixed vocabulary.

        Returns
        -------
        numpy.ndarray
            ``(n, H, W, 3)`` images, clipped to ``[0, 1]``.
        """
        x = self.tokenizer.decode(np.asarray(ids) - _V)
        side = int(round(np.sqrt(x.shape[1] / 3)))
        return np.asarray(np.clip(x, 0, 1).reshape(-1, side, side, 3), dtype=np.float64)

    def sequences(self, data: ImageText, order: str) -> IntArray:
        """Training sequences of captioned images.

        Parameters
        ----------
        data : ImageText
            The pairs.
        order : {'text-image', 'image-text'}
            Which comes first, the caption or the image.

        Returns
        -------
        numpy.ndarray
            ``(n, n_codes + 12)`` ids in the mixed vocabulary.

        Raises
        ------
        ValueError
            Unknown ``order``.
        """
        if order not in ORDERS:
            raise ValueError(f"order must be one of {ORDERS}, not {order!r}")
        n = len(data.captions)
        words = data.tokens[:, 1:9]
        image = np.concatenate(
            [
                np.full((n, 1), self.img),
                self.image_tokens(data.images),
                np.full((n, 1), self.end_img),
            ],
            axis=1,
        )
        parts = (words, image) if order == "text-image" else (image, words)
        return np.concatenate([np.full((n, 1), BOS), *parts, np.full((n, 1), EOS)], axis=1)

    def _continue(
        self, prompt: IntArray, steps: int, allowed: IntArray, temperature: float, seed: int
    ) -> IntArray:
        rng = np.random.default_rng(seed)
        ids = np.asarray(prompt, dtype=np.int64)
        hidden = np.full(self.vocab, -np.inf)
        hidden[allowed] = 0.0
        with nn.no_grad():
            for _ in range(steps):
                logits = self.lm(ids).data[:, -1] + hidden
                nxt = [nn.sample_logits(row, temperature, rng) for row in logits]
                ids = np.concatenate([ids, np.array(nxt, dtype=np.int64)[:, None]], axis=1)
        return ids[:, np.asarray(prompt).shape[1] :]

    def generate(self, tokens: IntArray, temperature: float = 0.0, seed: int = 0) -> FloatArray:
        """Draw an image for each caption.

        Only image codes may be sampled after ``<img>`` (a logit mask, as in DALL·E).

        Parameters
        ----------
        tokens : numpy.ndarray
            ``(n, 10)`` caption ids.
        temperature : float, default 0.0
            Divides the logits; 0 takes the most likely code.
        seed : int, default 0
            Seed of the draws.

        Returns
        -------
        numpy.ndarray
            ``(n, H, W, 3)`` images in ``[0, 1]``.
        """
        n = len(tokens)
        prompt = np.concatenate([tokens[:, :9], np.full((n, 1), self.img)], axis=1)
        codes = self._continue(prompt, self.n_codes, self.image_ids, temperature, seed)
        return self.decode_images(codes)

    def caption(self, images: FloatArray) -> tuple[str, ...]:
        """Write a caption for each image, taking the most likely word each time.

        The model must have been trained on the ``"image-text"`` order.

        Parameters
        ----------
        images : numpy.ndarray
            ``(n, H, W, 3)`` images in ``[0, 1]``.

        Returns
        -------
        tuple of str
            ``n`` captions of eight words.
        """
        n = len(images)
        prompt = np.concatenate(
            [
                np.full((n, 1), BOS),
                np.full((n, 1), self.img),
                self.image_tokens(images),
                np.full((n, 1), self.end_img),
            ],
            axis=1,
        )
        words = self._continue(prompt, 8, self.text_ids, 0.0, 0)
        ids = np.concatenate([np.full((n, 1), BOS), words, np.full((n, 1), EOS)], axis=1)
        return decode_captions(ids)


def train_mixed_modal(
    model: MixedModal,
    data: ImageText,
    orders: tuple[str, ...] = ORDERS,
    steps: int = 500,
    batch: int = 32,
    lr: float = 3e-3,
    seed: int = 0,
) -> nn.TrainResult:
    """Train on next-token cross-entropy with Adam, mixing the orders in every batch.

    ``orders=("text-image",)`` trains DALL·E's text-to-image model.

    Parameters
    ----------
    model : MixedModal
        The model to train, in place. Its image tokenizer stays fixed.
    data : ImageText
        The pairs. Every row is used; the ``train`` mask is ignored.
    orders : tuple of str, default ORDERS
        Sequence orders to train on; both by default.
    steps : int, default 500
        Adam steps.
    batch : int, default 32
        Sequences per step, drawn with replacement.
    lr : float, default 0.003
        Learning rate.
    seed : int, default 0
        Seed of the batches.

    Returns
    -------
    TrainResult
        The record of the run.
    """
    _validation.integer(steps, "steps", 1)
    seqs = np.concatenate([model.sequences(data, o) for o in orders])

    def sample(r: np.random.Generator) -> IntArray:
        return seqs[r.integers(0, len(seqs), batch)]

    def loss_fn(m: nn.Module, ids: IntArray) -> nn.Tensor:
        return model.lm.loss(ids[:, :-1], ids[:, 1:])

    opt = nn.Adam(model.lm.parameters(), lr=lr)
    return nn.train(model.lm, sample, loss_fn, opt, steps, seed, log_every=steps)
