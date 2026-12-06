"""Checkpoints for ``generativeaikit.diffusion``: the image and token models of the gallery.

Slugs (each a ``state_dict`` stored as float32):

- ``ddpm_shapes``: a class-conditional :class:`ConvDenoiser` on 16x16 shapes, trained with
  10% label dropout so it serves DDPM and classifier-free guidance.
- ``ldm``: a :class:`ConvAutoencoder` (``ae.*``) and a :class:`ScoreMLP` prior on its
  normalized latents (``prior.*``, plus ``mean`` and ``std``).
- ``dit``: a class-conditional :class:`TinyDiT` on the same images.
- ``d3pm``: an absorbing-state D3PM :class:`TokenDenoiser` on Dyck strings.
- ``llada``: a masked diffusion :class:`TokenDenoiser` (no time input) on Dyck strings.
- ``cola``: a :class:`TextVAE` (``vae.*``) and a latent :class:`ScoreMLP` prior on Dyck strings.
"""

from __future__ import annotations

import sys

import numpy as np

from generativeaikit import datasets
from generativeaikit import diffusion as df
from generativeaikit import neural as nn

T = 200
IMAGES = 2048
DYCK = dict(k=2, length=12)


def images(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """16x16 shapes in ``[-1, 1]``, NCHW, with the shape index as the label."""
    s = datasets.shapes(IMAGES, 16, seed=seed)
    return s.images.transpose(0, 3, 1, 2) * 2 - 1, s.shape


def dyck(seed: int) -> np.ndarray:
    return datasets.dyck(4096, DYCK["k"], DYCK["length"], seed=seed).tokens


def _fit(model, loss, steps, seed, lr=2e-3, log=200):
    opt = nn.AdamW(model.parameters(), lr=lr)
    res = nn.train(
        model,
        lambda r: r,
        loss,
        opt,
        steps,
        seed,
        log_every=log,
        schedule=lambda s: nn.cosine(s, lr, steps, warmup=min(50, steps // 2)),
        clip=1.0,
    )
    print(
        f"  {type(model).__name__}: {res.log_losses[0]:.3f} -> {res.log_losses[-1]:.3f}, "
        f"{res.seconds:.0f} s",
        file=sys.stderr,
    )
    return model


def _f32(prefix: str, model: nn.Module) -> dict[str, np.ndarray]:
    return {prefix + k: v.astype(np.float32) for k, v in model.state_dict().items()}


def _batch(data, size, rng, labels=None):
    i = rng.integers(0, len(data), size)
    return (data[i], None if labels is None else labels[i])


def build_ddpm(seed: int, steps: int = 3000) -> dict[str, np.ndarray]:
    x, y = images(seed)
    s = df.linear_schedule(T, 1e-4, 0.05)
    net = df.ConvDenoiser(3, width=24, n_classes=4, rng=seed)

    def loss(m, rng):
        xb, yb = _batch(x, 32, rng, y)
        return df.ddpm_loss(m, xb, s, rng, y=yb, p_uncond=0.1, null_class=4)

    return _f32("", _fit(net, loss, steps, seed))


def build_dit(seed: int, steps: int = 3000) -> dict[str, np.ndarray]:
    x, y = images(seed)
    s = df.linear_schedule(T, 1e-4, 0.05)
    net = df.TinyDiT(3, 16, patch=2, d=48, layers=3, heads=4, n_classes=4, rng=seed)

    def loss(m, rng):
        xb, yb = _batch(x, 32, rng, y)
        return df.ddpm_loss(m, xb, s, rng, y=yb, p_uncond=0.1, null_class=4)

    return _f32("", _fit(net, loss, steps, seed))


def build_ldm(seed: int, ae_steps: int = 1500, steps: int = 3000) -> dict[str, np.ndarray]:
    x, _ = images(seed)
    ae = df.ConvAutoencoder(3, latent=4, width=16, rng=seed)

    def rec(m, rng):
        xb = nn.Tensor(_batch(x, 32, rng)[0])
        return ((m(xb) - xb) ** 2).mean()

    _fit(ae, rec, ae_steps, seed)
    with nn.no_grad():
        z = ae.encode(nn.Tensor(x)).data.reshape(len(x), -1)
    mean, std = z.mean(0), z.std(0) + 1e-6
    zn = (z - mean) / std
    s = df.linear_schedule(T, 1e-4, 0.05)
    prior = df.ScoreMLP(zn.shape[1], 128, depth=3, rng=seed)
    _fit(prior, lambda m, rng: df.ddpm_loss(m, _batch(zn, 128, rng)[0], s, rng), steps, seed)
    return {
        **_f32("ae.", ae),
        **_f32("prior.", prior),
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
    }


def build_d3pm(seed: int, steps: int = 3000) -> dict[str, np.ndarray]:
    ids = dyck(seed)
    p = df.absorbing_process(4, 20)
    net = df.TokenDenoiser(5, 4, length=12, d=32, layers=2, heads=4, rng=seed)
    return _f32(
        "",
        _fit(
            net,
            lambda m, rng: df.d3pm_loss(m, _batch(ids, 64, rng)[0], p, rng, lam=1.0),
            steps,
            seed,
        ),
    )


def build_llada(seed: int, steps: int = 1500) -> dict[str, np.ndarray]:
    ids = dyck(seed)
    net = df.TokenDenoiser(5, 4, length=12, d=32, layers=2, heads=4, timed=False, rng=seed)
    return _f32(
        "",
        _fit(net, lambda m, rng: df.masked_loss(m, _batch(ids, 64, rng)[0], 4, rng), steps, seed),
    )


def build_cola(seed: int, vae_steps: int = 6000, steps: int = 8000) -> dict[str, np.ndarray]:
    ids = dyck(seed)
    vae = df.TextVAE(4, 12, latent=16, hidden=128, rng=seed)
    _fit(
        vae,
        lambda m, rng: df.vae_loss(m, _batch(ids, 128, rng)[0], rng, beta=0.01),
        vae_steps,
        seed,
    )
    z = df.encode_latents(vae, ids)
    mean, std = z.mean(0), z.std(0) + 1e-6
    zn = (z - mean) / std
    s = df.linear_schedule(T, 1e-4, 0.05)
    prior = df.ScoreMLP(16, 128, depth=3, rng=seed)
    _fit(prior, lambda m, rng: df.ddpm_loss(m, _batch(zn, 128, rng)[0], s, rng), steps, seed)
    return {
        **_f32("vae.", vae),
        **_f32("prior.", prior),
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
    }


def build(seed: int) -> dict[str, dict[str, np.ndarray]]:
    """Train every diffusion checkpoint (a few minutes on an M4)."""
    out = {}
    for slug, fn in (
        ("d3pm", build_d3pm),
        ("llada", build_llada),
        ("cola", build_cola),
        ("ldm", build_ldm),
        ("dit", build_dit),
        ("ddpm_shapes", build_ddpm),
    ):
        print(slug, file=sys.stderr)
        out[slug] = fn(seed)
    return out
