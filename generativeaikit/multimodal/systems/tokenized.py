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
    """Train an ``generativeaikit.autoencoders.VQVAE`` turning each image into ``n_codes`` tokens.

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
    tokenizer : generativeaikit.autoencoders.VQVAE
        A trained image tokenizer.
    d_model, n_layers, n_heads
        Size of the ``generativeaikit.neural.TinyGPT`` over the mixed sequence.
    seed
        Initialization seed.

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
        """Ids of the caption words that can appear in a caption."""
        return np.arange(3, _V, dtype=np.int64)

    @property
    def image_ids(self) -> IntArray:
        """Ids of the image codes."""
        return np.arange(_V, _V + self.codebook_size, dtype=np.int64)

    def image_tokens(self, images: FloatArray) -> IntArray:
        """``(n, n_codes)`` mixed-vocabulary ids of ``(n, H, W, 3)`` images."""
        codes = self.tokenizer.encode(images.reshape(len(images), -1))
        return np.asarray(codes + _V, dtype=np.int64)

    def decode_images(self, ids: IntArray) -> FloatArray:
        """``(n, H, W, 3)`` images, clipped to ``[0, 1]``, from mixed-vocabulary ids."""
        x = self.tokenizer.decode(np.asarray(ids) - _V)
        side = int(round(np.sqrt(x.shape[1] / 3)))
        return np.asarray(np.clip(x, 0, 1).reshape(-1, side, side, 3), dtype=np.float64)

    def sequences(self, data: ImageText, order: str) -> IntArray:
        """``(n, length)`` training sequences in ``order``, one of :data:`ORDERS`."""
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
        """``(n, H, W, 3)`` images drawn for the ``(n, 10)`` captions ``tokens``.

        Only image codes may be sampled after ``<img>`` (a logit mask, as in DALL·E).
        """
        n = len(tokens)
        prompt = np.concatenate([tokens[:, :9], np.full((n, 1), self.img)], axis=1)
        codes = self._continue(prompt, self.n_codes, self.image_ids, temperature, seed)
        return self.decode_images(codes)

    def caption(self, images: FloatArray) -> tuple[str, ...]:
        """Greedy captions of ``(n, H, W, 3)`` images, read from the image-text order."""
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
    """Next-token cross-entropy over sequences in each of ``orders``, mixed in every batch.

    ``orders=("text-image",)`` trains DALL·E's text-to-image model.
    """
    _validation.integer(steps, "steps", 1)
    seqs = np.concatenate([model.sequences(data, o) for o in orders])

    def sample(r: np.random.Generator) -> IntArray:
        return seqs[r.integers(0, len(seqs), batch)]

    def loss_fn(m: nn.Module, ids: IntArray) -> nn.Tensor:
        return model.lm.loss(ids[:, :-1], ids[:, 1:])

    opt = nn.Adam(model.lm.parameters(), lr=lr)
    return nn.train(model.lm, sample, loss_fn, opt, steps, seed, log_every=steps)
