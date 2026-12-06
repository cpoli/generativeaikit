"""Text-to-image GANs with a matching-aware discriminator (Reed et al., 2016)."""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.adversarial.systems import discriminator_loss, generator_loss
from generativeaikit.multimodal.core.base import FloatArray, ImageText, IntArray

__all__ = ["TextGAN", "gan_cls_loss", "image_attributes", "train_text_gan"]


def gan_cls_loss(right: nn.Tensor, wrong: nn.Tensor, fake: nn.Tensor) -> nn.Tensor:
    """The GAN-CLS discriminator loss on logits for three kinds of pairs.

    :math:`L_D = -\\log s_r - \\tfrac12[\\log(1 - s_w) + \\log(1 - s_f)]` with
    :math:`s_r` a real image with its caption, :math:`s_w` a real image with a mismatched
    caption and :math:`s_f` a generated image with its caption: the discriminator must
    judge the pairing, not only realism (Reed et al., 2016, Algorithm 1).

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> z = nn.Tensor(np.zeros(4))
    >>> bool(abs(gan_cls_loss(z, z, z).item() - 2 * np.log(2)) < 1e-12)
    True
    """
    out: nn.Tensor = 0.5 * discriminator_loss(right, wrong) + 0.5 * discriminator_loss(right, fake)
    return out


class TextGAN(nn.Module):
    """An MLP generator and a matching-aware MLP discriminator, both reading the caption.

    The text feature is the caption's bag of words. The generator maps noise and text
    to ``(H, W, 3)`` pixels in ``[0, 1]``; the discriminator scores an (image, text) pair.

    Parameters
    ----------
    image_size
        Image side.
    noise
        Noise width.
    hidden
        Hidden width of both networks.
    text_dim
        Width of the learned text embedding.
    seed
        Initialization seed.

    References
    ----------
    Reed, S. et al. (2016). Generative adversarial text to image synthesis. ICML 2016.

    Examples
    --------
    >>> from generativeaikit.multimodal import image_text
    >>> TextGAN(hidden=8).generate(image_text(3, seed=0).tokens).shape
    (3, 8, 8, 3)
    """

    def __init__(
        self,
        image_size: int = 8,
        noise: int = 8,
        hidden: int = 64,
        text_dim: int = 16,
        seed: int = 0,
    ) -> None:
        super().__init__()
        _validation.seed(seed)
        rng = np.random.default_rng(seed)
        self.size = image_size
        self.noise = noise
        pixels = image_size * image_size * 3
        self.g_text = nn.Linear(22, text_dim, rng=rng)
        self.g1 = nn.Linear(noise + text_dim, hidden, rng=rng)
        self.g2 = nn.Linear(hidden, pixels, rng=rng)
        self.d_text = nn.Linear(22, text_dim, rng=rng)
        self.d1 = nn.Linear(pixels + text_dim, hidden, rng=rng)
        self.d2 = nn.Linear(hidden, 1, rng=rng)

    def generator_parameters(self) -> list[nn.Tensor]:
        """Parameters of the generator half."""
        return [*self.g_text.parameters(), *self.g1.parameters(), *self.g2.parameters()]

    def discriminator_parameters(self) -> list[nn.Tensor]:
        """Parameters of the discriminator half."""
        return [*self.d_text.parameters(), *self.d1.parameters(), *self.d2.parameters()]

    def _generate(self, tokens: IntArray, z: FloatArray) -> nn.Tensor:
        t = nn.relu(self.g_text(nn.Tensor(_bag(tokens))))
        h = nn.relu(self.g1(nn.concat([nn.Tensor(z), t], axis=1)))
        return nn.sigmoid(self.g2(h))

    def score(self, pixels: nn.Tensor, tokens: IntArray) -> nn.Tensor:
        """``(B,)`` discriminator logits of (flattened image, caption) pairs."""
        t = nn.relu(self.d_text(nn.Tensor(_bag(tokens))))
        h = nn.relu(self.d1(nn.concat([pixels, t], axis=1)))
        return nn.reshape(self.d2(h), (-1,))

    def generate(self, tokens: IntArray, seed: int = 0) -> FloatArray:
        """``(n, H, W, 3)`` images for the captions ``tokens``."""
        z = np.random.default_rng(seed).standard_normal((len(tokens), self.noise))
        with nn.no_grad():
            x = self._generate(tokens, z).data
        return np.asarray(x.reshape(len(tokens), self.size, self.size, 3), dtype=np.float64)


def _bag(tokens: IntArray) -> FloatArray:
    eye = np.eye(22)
    return np.asarray(eye[np.asarray(tokens)].sum(axis=1), dtype=np.float64)


def train_text_gan(
    model: TextGAN,
    data: ImageText,
    steps: int = 500,
    batch: int = 32,
    lr: float = 2e-3,
    matching_aware: bool = True,
    seed: int = 0,
) -> FloatArray:
    """Alternate one discriminator and one generator Adam step; returns ``(steps, 2)`` losses.

    With ``matching_aware=False`` the discriminator never sees mismatched pairs (the
    plain conditional GAN that Reed et al. compare against).
    """
    _validation.integer(steps, "steps", 1)
    rng = np.random.default_rng(seed)
    opt_d = nn.Adam(model.discriminator_parameters(), lr=lr, betas=(0.5, 0.999))
    opt_g = nn.Adam(model.generator_parameters(), lr=lr, betas=(0.5, 0.999))
    pixels = data.pixels
    out = np.empty((steps, 2))
    for s in range(steps):
        rows = rng.integers(0, len(pixels), batch)
        other = rng.integers(0, len(pixels), batch)
        tok, wrong = data.tokens[rows], data.tokens[other]
        z = rng.standard_normal((batch, model.noise))
        real = nn.Tensor(pixels[rows])
        with nn.no_grad():
            fake = nn.Tensor(model._generate(tok, z).data)
        s_r, s_f = model.score(real, tok), model.score(fake, tok)
        if matching_aware:
            loss_d = gan_cls_loss(s_r, model.score(real, wrong), s_f)
        else:
            loss_d = discriminator_loss(s_r, s_f)
        opt_d.zero_grad()
        loss_d.backward()
        opt_d.step()
        loss_g = generator_loss(model.score(model._generate(tok, z), tok))
        opt_g.zero_grad()
        model.zero_grad()
        loss_g.backward()
        opt_g.step()
        out[s] = loss_d.item(), loss_g.item()
    return out


def image_attributes(images: FloatArray, reference: ImageText) -> tuple[IntArray, IntArray]:
    """Read ``(colour, position)`` back off images, calibrated on real ``reference`` images.

    Colour is the nearest class mean of the lit pixels' mean RGB; position is the quadrant
    of the lit pixels' centroid. Returns ``(-1, -1)`` for a blank image.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.multimodal import image_text
    >>> d = image_text(200, seed=0)
    >>> colour, position = image_attributes(d.images, d)
    >>> float((colour == d.colour).mean()), bool((position == d.position).mean() > 0.9)
    (1.0, True)
    """
    ref = _mean_colour(reference.images)
    means = np.stack([ref[reference.colour == c].mean(axis=0) for c in range(6)])
    n, H, W, _ = images.shape
    lit = images.max(axis=-1) > 0.5
    mc = _mean_colour(images)
    colour = np.argmin(((mc[:, None] - means[None]) ** 2).sum(-1), axis=1)
    ys, xs = np.mgrid[0:H, 0:W]
    count = lit.sum(axis=(1, 2))
    safe = np.maximum(count, 1)
    cy = (lit * ys).sum(axis=(1, 2)) / safe
    cx = (lit * xs).sum(axis=(1, 2)) / safe
    position = 2 * (cy >= H / 2) + (cx >= W / 2)
    blank = count == 0
    colour[blank] = -1
    position[blank] = -1
    return colour.astype(np.int64), position.astype(np.int64)


def _mean_colour(images: FloatArray) -> FloatArray:
    lit = (images.max(axis=-1) > 0.5)[..., None]
    return np.asarray((images * lit).sum(axis=(1, 2)) / np.maximum(lit.sum(axis=(1, 2)), 1))
