"""Checkpoints for :mod:`generativeaikit.adversarial`: the StyleGAN of the truncation example.

Loaded by :func:`generativeaikit.adversarial.stylegan_digits`. Weights are stored as float32
(PLAN.md D7); training takes about 20 seconds on an M4.

Slugs
-----
``stylegan_digits``
    A :class:`~generativeaikit.adversarial.StyleGenerator` trained by
    :func:`~generativeaikit.adversarial.train_gan` for 1000 steps on 1024 8x8
    ``generativeaikit.datasets.digits``, against a discriminator with the minibatch
    standard deviation channel.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import adversarial as adv
from generativeaikit import datasets


def build(seed: int) -> dict[str, dict[str, np.ndarray]]:
    """Train the StyleGAN of ``examples/adversarial/images/plot_17_truncation.py``."""
    del seed  # fixed seeds, so the example's numbers are stable
    X = datasets.digits(1024, 8, seed=0).images[:, None]

    def sample_real(gen: np.random.Generator, n: int) -> np.ndarray:
        return X[gen.integers(len(X), size=n)]

    G = adv.StyleGenerator(8, 8, size=8, width=16, rng=0)
    D = adv.ConvDiscriminator(size=8, width=16, minibatch_std=True, rng=10)
    adv.train_gan(
        G, D, sample_real, 8, steps=1000, batch=32, lr_g=2e-3, lr_d=2e-3, snapshot_size=64, seed=0
    )
    state = {k: np.asarray(v, dtype=np.float32) for k, v in G.state_dict().items()}
    return {"stylegan_digits": state}
