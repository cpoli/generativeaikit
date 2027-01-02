"""The adversarial game (Goodfellow et al. 2014) and one training loop for its variants.

:func:`train_gan` alternates ``n_critic`` discriminator steps with one generator step.
Its options switch on the later entries: the Wasserstein loss and weight clipping
(Arjovsky et al. 2017), the gradient penalty (Gulrajani et al. 2017), the R1 penalty
(Mescheder et al. 2018) with its counterpart R2 on generated data, the relativistic
loss (Jolicoeur-Martineau 2019), unrolling (Metz et al. 2017), class conditioning (Mirza and
Osindero 2014) and separate learning rates (Heusel et al. 2017).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.adversarial.core.base import GANResult
from generativeaikit.adversarial.systems.augmentation import AdaptiveAugment
from generativeaikit.adversarial.systems.feature_matching import feature_matching_loss
from generativeaikit.adversarial.systems.losses import LOSSES, discriminator_loss, generator_loss
from generativeaikit.adversarial.systems.networks import Critic, r1_penalty
from generativeaikit.adversarial.systems.networks import gradient_penalty as _gp
from generativeaikit.adversarial.systems.unrolled import unrolled_gradient
from generativeaikit.adversarial.utils import one_hot
from generativeaikit.constants import DEFAULT_SEED

__all__ = [
    "condition",
    "gan_value",
    "jensen_shannon",
    "optimal_discriminator",
    "train_gan",
]

Array = npt.NDArray[np.float64]


def _distributions(p: npt.ArrayLike, q: npt.ArrayLike) -> tuple[Array, Array]:
    p_arr = _validation.array(np.asarray(p, dtype=float), "p", ndim=1, finite=True)
    q_arr = _validation.array(np.asarray(q, dtype=float), "q", shape=p_arr.shape, finite=True)
    for name, d in (("p", p_arr), ("q", q_arr)):
        if d.min() < 0 or abs(d.sum() - 1) > 1e-9:
            raise ValueError(f"{name} must be a probability vector")
    return p_arr, q_arr


def optimal_discriminator(p: npt.ArrayLike, q: npt.ArrayLike) -> Array:
    """``D*(x) = p(x) / (p(x) + q(x))``, the best response to a fixed generator.

    Goodfellow et al. (2014), Proposition 1, for data distribution ``p`` and model
    distribution ``q`` on a finite set (``1/2`` where both vanish).

    Parameters
    ----------
    p, q : array_like
        ``(n,)`` data and model distributions; each is non-negative and sums to 1.

    Returns
    -------
    ndarray
        ``(n,)`` probabilities that each point is real.

    Examples
    --------
    >>> optimal_discriminator([0.5, 0.5, 0.0], [0.0, 0.5, 0.5]).tolist()
    [1.0, 0.5, 0.0]
    """
    p_arr, q_arr = _distributions(p, q)
    s = p_arr + q_arr
    return np.where(s > 0, p_arr / np.where(s > 0, s, 1.0), 0.5)


def gan_value(d: npt.ArrayLike, p: npt.ArrayLike, q: npt.ArrayLike) -> float:
    """``V(D, G) = E_p log D(x) + E_q log(1 - D(x))`` on a finite set (``0 log 0 = 0``).

    Parameters
    ----------
    d : array_like
        ``(n,)`` discriminator outputs, probabilities in ``[0, 1]``.
    p, q : array_like
        ``(n,)`` data and model distributions; each is non-negative and sums to 1.

    Returns
    -------
    float
        The value in nats, at most 0.

    Examples
    --------
    >>> import numpy as np
    >>> bool(np.isclose(gan_value([0.5, 0.5], [0.5, 0.5], [0.5, 0.5]), -np.log(4)))
    True
    """
    p_arr, q_arr = _distributions(p, q)
    d_arr = np.asarray(d, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(p_arr > 0, p_arr * np.log(d_arr), 0.0)
        b = np.where(q_arr > 0, q_arr * np.log1p(-d_arr), 0.0)
    return float(a.sum() + b.sum())


def jensen_shannon(p: npt.ArrayLike, q: npt.ArrayLike) -> float:
    """The Jensen-Shannon divergence in nats; ``max_D V(D, G) = -log 4 + 2 JSD(p || q)``.

    Parameters
    ----------
    p, q : array_like
        ``(n,)`` data and model distributions; each is non-negative and sums to 1.

    Returns
    -------
    float
        The divergence, from 0 (equal) to ``log 2`` (disjoint supports).

    Examples
    --------
    >>> import numpy as np
    >>> bool(np.isclose(jensen_shannon([1, 0], [0, 1]), np.log(2)))
    True
    """
    p_arr, q_arr = _distributions(p, q)
    m = (p_arr + q_arr) / 2

    def kl(a: Array) -> float:
        pos = a > 0
        return float(np.sum(a[pos] * np.log(a[pos] / m[pos])))

    return 0.5 * kl(p_arr) + 0.5 * kl(q_arr)


def condition(x: nn.Tensor, y: Array) -> nn.Tensor:
    """Append one-hot labels ``y`` to inputs ``x``: as columns, or as constant image planes.

    Mirza and Osindero (2014) feed the label to both players; for images it becomes
    ``k`` extra channels, one of which is all ones.

    Parameters
    ----------
    x : ~generativeaikit.neural.Tensor
        ``(B, d)`` vectors or ``(B, C, H, W)`` images.
    y : ndarray
        ``(B, k)`` one-hot labels, as :func:`~generativeaikit.adversarial.utils.one_hot` returns.

    Returns
    -------
    ~generativeaikit.neural.Tensor
        ``(B, d + k)`` vectors or ``(B, C + k, H, W)`` images.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> condition(nn.Tensor(np.zeros((2, 3))), np.eye(2)).shape
    (2, 5)
    >>> condition(nn.Tensor(np.zeros((2, 1, 4, 4))), np.eye(2)).shape
    (2, 3, 4, 4)
    """
    if x.ndim == 2:
        return nn.concat([x, nn.Tensor(y)], axis=1)
    planes = np.broadcast_to(y[:, :, None, None], (y.shape[0], y.shape[1], *x.shape[2:]))
    return nn.concat([x, nn.Tensor(np.ascontiguousarray(planes))], axis=1)


def _optimizer(params: list[nn.Tensor], name: str, lr: float, betas: tuple[float, float]) -> Any:
    if name == "adam":
        return nn.Adam(params, lr=lr, betas=betas)
    return nn.SGD(params, lr=lr)


def train_gan(
    generator: nn.Module,
    discriminator: nn.Module,
    sample_real: Callable[[np.random.Generator, int], Any],
    latent_dim: int,
    *,
    steps: int,
    batch: int = 128,
    loss: str = "nonsaturating",
    lr_g: float = 1e-3,
    lr_d: float = 1e-3,
    betas: tuple[float, float] = (0.5, 0.999),
    optimizer: str = "adam",
    n_critic: int = 1,
    weight_clip: float | None = None,
    gradient_penalty: float = 0.0,
    r1: float = 0.0,
    r2: float = 0.0,
    unroll: int = 0,
    unroll_lr: float | None = None,
    num_classes: int | None = None,
    feature_matching: bool = False,
    augment: Callable[[nn.Tensor, np.random.Generator], nn.Tensor] | None = None,
    snapshot_every: int | None = None,
    snapshot_size: int = 512,
    seed: int = DEFAULT_SEED,
) -> GANResult:
    """Train ``generator`` against ``discriminator`` by alternating gradient steps.

    Parameters
    ----------
    generator : ~generativeaikit.neural.Module
        Maps ``(B, latent_dim [+ num_classes])`` normal latents to samples.
    discriminator : ~generativeaikit.neural.Module
        Maps samples (with label columns or planes appended when conditional) to
        ``(B,)`` logits or critic values. The penalties need a :class:`Critic`.
    sample_real : callable
        ``sample_real(rng, batch)`` returns a real batch, or ``(batch, labels)`` when
        ``num_classes`` is set.
    latent_dim : int
        Dimension of the noise ``z``.
    steps : int
        Generator steps.
    batch : int
        Batch size of both players.
    loss : {"minimax", "nonsaturating", "wasserstein", "hinge", "least_squares", "relativistic"}
        See :func:`discriminator_loss` and :func:`generator_loss`.
    lr_g, lr_d : float
        Learning rates; unequal rates are the two time-scale update rule (TTUR).
    betas : tuple of float
        Adam moments; ``(0.5, 0.999)`` is the DCGAN choice (Radford et al. 2016).
    optimizer : {"adam", "sgd"}
        Optimizer of both players.
    n_critic : int
        Discriminator steps per generator step (5 in WGAN).
    weight_clip : float, optional
        Clip every discriminator parameter to ``[-c, c]`` after each step (WGAN).
    gradient_penalty : float
        ``lambda`` of the WGAN-GP term ``lambda E (|grad f(x_hat)| - 1)^2`` on random
        interpolates ``x_hat`` of real and fake samples.
    r1 : float
        ``gamma`` of the R1 term ``gamma / 2 E |grad D(x)|^2`` on real samples.
    r2 : float
        ``gamma`` of the R2 term ``gamma / 2 E |grad D(G(z))|^2`` on generated samples.
        With ``loss="relativistic"`` and ``r1 = r2`` this is the objective of R3GAN
        (Huang et al. 2024).
    unroll : int
        Unrolled discriminator steps in the generator's gradient (Metz et al. 2017).
    unroll_lr : float, optional
        Step size of the unrolled steps; ``lr_d`` by default.
    num_classes : int, optional
        Train a conditional GAN on ``(sample, label)`` pairs.
    feature_matching : bool
        Replace the generator loss by :func:`feature_matching_loss` on
        ``discriminator.features`` of a real and a fake batch (Salimans et al. 2016).
    augment : callable, optional
        ``augment(images, rng)`` is applied to everything the discriminator sees, real and
        generated, in both players' steps: :func:`diff_augment` or an
        :class:`AdaptiveAugment`, whose ``update`` is called after each discriminator step.
    snapshot_every : int, optional
        Record generator outputs on a fixed latent batch at step 0, every
        ``snapshot_every`` steps and at the end (only at the end by default).
    snapshot_size : int
        Size of the fixed latent batch. Conditional snapshots cycle through the labels.
    seed : int
        Seed of the batches, latents and interpolation weights.

    Returns
    -------
    GANResult

    Raises
    ------
    ValueError
        Unknown ``loss`` or ``optimizer``, a penalty on a conditional or non-critic
        discriminator, unrolling a conditional GAN, or feature matching that is
        conditional, unrolled or without a ``features`` method; an augmentation
        combined with labels, unrolling, feature matching or gradient penalties.

    Examples
    --------
    >>> from generativeaikit import adversarial as adv
    >>> G, D = adv.mlp_generator(2, hidden=16), adv.Critic([2, 16, 1], rng=1)
    >>> r = train_gan(G, D, adv.mixture_sampler(), 2, steps=5, batch=32, snapshot_size=10)
    >>> r.d_losses.shape, r.final_samples.shape
    ((5,), (10, 2))
    """
    if loss not in LOSSES:
        raise ValueError(f"loss must be one of {LOSSES}, not {loss!r}")
    if optimizer not in ("adam", "sgd"):
        raise ValueError("optimizer must be 'adam' or 'sgd'")
    for name, value in (("steps", steps), ("batch", batch), ("n_critic", n_critic)):
        _validation.integer(value, name, minimum=1)
    _validation.integer(unroll, "unroll")
    _validation.seed(seed)
    penalized = gradient_penalty > 0 or r1 > 0 or r2 > 0
    if penalized and (num_classes is not None or not hasattr(discriminator, "input_gradient")):
        raise ValueError("gradient penalties need an unconditional Critic")
    if unroll and num_classes is not None:
        raise ValueError("unrolling is implemented for unconditional GANs only")
    if feature_matching and (
        num_classes is not None or unroll or not hasattr(discriminator, "features")
    ):
        raise ValueError(
            "feature matching needs an unconditional, non-unrolled discriminator with .features"
        )
    if augment is not None and (num_classes is not None or unroll or feature_matching or penalized):
        raise ValueError(
            "augment needs an unconditional GAN without unrolling, feature matching or "
            "gradient penalties"
        )
    rng = np.random.default_rng(seed)
    opt_g = _optimizer(generator.parameters(), optimizer, lr_g, betas)
    d_params = discriminator.parameters()
    opt_d = _optimizer(d_params, optimizer, lr_d, betas)
    fixed_z = np.random.default_rng(seed + 1).normal(size=(snapshot_size, latent_dim))
    fixed_y = (
        None
        if num_classes is None
        else one_hot(np.arange(snapshot_size) % num_classes, num_classes)
    )

    def draw() -> tuple[Array, Array | None]:
        out = sample_real(rng, batch)
        if num_classes is None:
            return np.asarray(out, dtype=float), None
        x, labels = out
        return np.asarray(x, dtype=float), one_hot(labels, num_classes)

    def generate(z: Array, y: Array | None) -> nn.Tensor:
        zt = nn.Tensor(z)
        out: nn.Tensor = generator(zt if y is None else condition(zt, y))
        return out

    def judge(x: nn.Tensor, y: Array | None) -> nn.Tensor:
        if augment is not None:
            x = augment(x, rng)
        out: nn.Tensor = discriminator(x if y is None else condition(x, y))
        return out

    snapshot_steps, snapshots = [], []

    def snapshot(step: int) -> None:
        mode = generator.training
        generator.eval()
        snapshots.append(generate(fixed_z, fixed_y).data.copy())
        generator.train(mode)
        snapshot_steps.append(step)

    if snapshot_every is not None:
        _validation.integer(snapshot_every, "snapshot_every", minimum=1)
        snapshot(0)
    d_losses, g_losses = np.zeros(steps), np.zeros(steps)
    start = time.perf_counter()
    for step in range(steps):
        for _ in range(n_critic):
            x, y = draw()
            z = rng.normal(size=(batch, latent_dim))
            fake = generate(z, y).data
            real_t = nn.Tensor(x)
            real_logits = judge(real_t, y)
            d_loss = discriminator_loss(real_logits, judge(nn.Tensor(fake), y), loss)
            if gradient_penalty > 0:
                d_loss = d_loss + gradient_penalty * _gp(cast(Critic, discriminator), x, fake, rng)
            if r1 > 0:
                d_loss = d_loss + (r1 / 2) * r1_penalty(cast(Critic, discriminator), x)
            if r2 > 0:
                d_loss = d_loss + (r2 / 2) * r1_penalty(cast(Critic, discriminator), fake)
            discriminator.zero_grad()
            d_loss.backward()
            opt_d.step()
            if weight_clip is not None:
                for p in d_params:
                    np.clip(p.data, -weight_clip, weight_clip, out=p.data)
            if isinstance(augment, AdaptiveAugment):
                augment.update(real_logits.data)
        d_losses[step] = d_loss.item()
        z = rng.normal(size=(batch, latent_dim))
        generator.zero_grad()
        if unroll:
            x, _ = draw()
            u = unrolled_gradient(
                generator,
                discriminator,
                z,
                x,
                unroll,
                lr_d if unroll_lr is None else unroll_lr,
                loss,
            )
            for p, grad in zip(generator.parameters(), u.grads, strict=True):
                p.grad = grad
            g_losses[step] = u.surrogate_loss
        elif feature_matching:
            x, _ = draw()
            feats = cast(Any, discriminator).features
            g_loss = feature_matching_loss(feats(nn.Tensor(x)), feats(generate(z, None)))
            g_loss.backward()
            g_losses[step] = g_loss.item()
        else:
            y = None
            if num_classes is not None:
                y = one_hot(rng.integers(num_classes, size=batch), num_classes)
            g_real = None
            if loss == "relativistic":
                x, y = draw()
                g_real = judge(nn.Tensor(x), y)
            g_loss = generator_loss(judge(generate(z, y), y), loss, g_real)
            g_loss.backward()
            g_losses[step] = g_loss.item()
        opt_g.step()
        if snapshot_every is not None and (step + 1) % snapshot_every == 0:
            snapshot(step + 1)
    seconds = time.perf_counter() - start
    if not snapshot_steps or snapshot_steps[-1] != steps:
        snapshot(steps)
    return GANResult(
        d_losses=d_losses,
        g_losses=g_losses,
        snapshot_steps=np.asarray(snapshot_steps, dtype=np.int64),
        snapshots=np.stack(snapshots),
        seconds=seconds,
    )
