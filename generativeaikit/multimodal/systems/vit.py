"""The Vision Transformer: an image as a sequence of patch tokens (Dosovitskiy et al., 2020).

A small ViT trained to read the four attributes of a shape image is also the frozen
"vision encoder" that the Flamingo, BLIP-2 and LLaVA bridges look through.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.multimodal.core.base import AttributeScores, FloatArray, ImageText, IntArray

__all__ = ["ATTRIBUTE_CLASSES", "ViT", "attribute_loss", "patches", "train_vit", "vit_scores"]

ATTRIBUTE_CLASSES: tuple[int, ...] = (4, 6, 2, 4)
"""Number of classes of shape, colour, size and position, the four ViT heads."""


def patches(images: FloatArray, patch: int) -> FloatArray:
    """``(n, P, patch * patch * C)`` non-overlapping patches of ``(n, H, W, C)`` images, row-major.

    Raises
    ------
    ValueError
        ``patch`` does not divide the image side.

    Examples
    --------
    >>> import numpy as np
    >>> patches(np.zeros((2, 8, 8, 3)), 4).shape
    (2, 4, 48)
    """
    x = _validation.array(images, "images", ndim=4, kind="fiu")
    n, H, W, C = x.shape
    _validation.integer(patch, "patch", 1)
    if H % patch or W % patch:
        raise ValueError(f"patch {patch} must divide the image size {H}x{W}")
    g = x.reshape(n, H // patch, patch, W // patch, patch, C).transpose(0, 1, 3, 2, 4, 5)
    return np.asarray(g.reshape(n, -1, patch * patch * C), dtype=np.float64)


class ViT(nn.Module):
    """Patch embedding, a ``[CLS]`` token, learned positions and bidirectional blocks.

    Parameters
    ----------
    image_size, patch, channels
        Square image side, patch side and colour channels.
    d_model, n_layers, n_heads
        Transformer width, depth and heads.
    n_classes
        Width of the linear head on the ``[CLS]`` output; the default is the four
        attribute heads of :data:`ATTRIBUTE_CLASSES` side by side.
    positions
        Add learned position embeddings. Without them the model cannot tell where a
        patch was: its ``[CLS]`` output is invariant to shuffling the patches.
    seed
        Initialization seed.

    References
    ----------
    Dosovitskiy, A. et al. (2021). An image is worth 16x16 words: transformers for image
    recognition at scale. ICLR (arXiv 2010.11929, 2020).

    Examples
    --------
    >>> import numpy as np
    >>> ViT()(np.zeros((2, 8, 8, 3))).shape
    (2, 16)
    """

    def __init__(
        self,
        image_size: int = 8,
        patch: int = 4,
        channels: int = 3,
        d_model: int = 32,
        n_layers: int = 2,
        n_heads: int = 2,
        n_classes: int = sum(ATTRIBUTE_CLASSES),
        positions: bool = True,
        seed: int = 0,
    ) -> None:
        super().__init__()
        _validation.seed(seed)
        if image_size % patch:
            raise ValueError(f"patch {patch} must divide image_size {image_size}")
        rng = np.random.default_rng(seed)
        self.patch = patch
        self.n_patches = (image_size // patch) ** 2
        self.embed = nn.Linear(patch * patch * channels, d_model, rng=rng)
        self.cls = nn.Tensor(nn.init_normal((1, 1, d_model), rng), requires_grad=True)
        self.pos = nn.Embedding(self.n_patches + 1, d_model, rng=rng) if positions else None
        self.blocks = [nn.TransformerBlock(d_model, n_heads, rng=rng) for _ in range(n_layers)]
        for block in self.blocks:
            block.attn.causal = False
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes, rng=rng)

    def tokens(self, images: FloatArray) -> nn.Tensor:
        """``(B, 1 + P, d_model)`` output tokens, ``[CLS]`` first."""
        p = nn.Tensor(patches(images, self.patch))
        x = self.embed(p)
        cls = nn.Tensor(np.ones((x.shape[0], 1, 1))) * self.cls
        x = nn.concat([cls, x], axis=1)
        if self.pos is not None:
            x = x + self.pos(np.arange(self.n_patches + 1))
        for block in self.blocks:
            x = block(x)
        out: nn.Tensor = self.ln(x)
        return out

    def forward(self, images: FloatArray) -> nn.Tensor:
        """``(B, n_classes)`` logits from the ``[CLS]`` token."""
        out: nn.Tensor = self.head(nn.getitem(self.tokens(images), (slice(None), 0)))
        return out


def _targets(data: ImageText, idx: IntArray) -> list[IntArray]:
    return [data.shape[idx], data.colour[idx], data.size[idx], data.position[idx]]


def attribute_loss(logits: nn.Tensor, data: ImageText, idx: IntArray) -> nn.Tensor:
    """Sum of the four cross-entropies of the attribute heads on examples ``idx``."""
    total: nn.Tensor | None = None
    start = 0
    for k, y in zip(ATTRIBUTE_CLASSES, _targets(data, idx), strict=True):
        ce = nn.cross_entropy(nn.getitem(logits, (slice(None), slice(start, start + k))), y)
        total = ce if total is None else total + ce
        start += k
    assert total is not None
    return total


def train_vit(
    model: ViT, data: ImageText, steps: int = 300, batch: int = 64, lr: float = 3e-3, seed: int = 0
) -> nn.TrainResult:
    """Train the attribute heads with Adam on all of ``data``."""
    n = len(data.captions)

    def loss_fn(m: nn.Module, b: IntArray) -> nn.Tensor:
        return attribute_loss(m(data.images[b]), data, b)

    opt = nn.Adam(model.parameters(), lr=lr)
    return nn.train(
        model, lambda r: r.integers(0, n, batch), loss_fn, opt, steps, seed, log_every=steps
    )


def vit_scores(model: ViT, data: ImageText) -> AttributeScores:
    """Accuracy of each attribute head, and of all four together."""
    with nn.no_grad():
        logits = model(data.images).data
    hits, start = [], 0
    for k, y in zip(ATTRIBUTE_CLASSES, _targets(data, np.arange(len(data.captions))), strict=True):
        hits.append(np.argmax(logits[:, start : start + k], axis=1) == y)
        start += k
    h = np.stack(hits, axis=1)
    m = h.mean(axis=0)
    return AttributeScores(
        float(m[0]), float(m[1]), float(m[2]), float(m[3]), float(h.all(axis=1).mean())
    )
