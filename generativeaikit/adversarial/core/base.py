"""Frozen result dataclasses shared by :mod:`generativeaikit.adversarial`."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn

__all__ = [
    "BiGANResult",
    "CycleResult",
    "DivergenceEstimate",
    "DomainAdaptation",
    "GANResult",
    "GameTrajectory",
    "ImitationResult",
    "InfoGANResult",
    "ModeCoverage",
    "PMResult",
    "ParallelLines",
    "ProgressiveResult",
    "SpectralNorm",
    "TranslationResult",
    "UnrolledGradient",
    "VQGANResult",
]

Array = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class SpectralNorm:
    """A power-iteration estimate of a matrix's largest singular value.

    Attributes
    ----------
    sigma : float
        ``u^T W v`` after the last step.
    u, v : ndarray
        Unit left and right singular vector estimates.
    history : ndarray
        ``sigma`` after each step.
    """

    sigma: float
    u: Array
    v: Array
    history: Array


@dataclass(frozen=True)
class GANResult:
    """The record of one adversarial training run.

    Attributes
    ----------
    d_losses, g_losses : ndarray
        ``(steps,)`` discriminator and generator losses at every step.
    snapshot_steps : ndarray
        ``(S,)`` steps after which ``snapshots`` were taken.
    snapshots : ndarray
        ``(S, n, *data_shape)`` generator outputs on a fixed latent batch.
    seconds : float
        Wall-clock training time.
    """

    d_losses: Array
    g_losses: Array
    snapshot_steps: IntArray
    snapshots: Array
    seconds: float

    @property
    def final_samples(self) -> Array:
        """The generator samples of the last snapshot.

        Returns
        -------
        ndarray
            ``snapshots[-1]``, one row per latent vector.
        """
        return np.asarray(self.snapshots[-1], dtype=np.float64)


@dataclass(frozen=True)
class ModeCoverage:
    """How many modes of a mixture a set of samples reaches (Metz et al. 2017, sec. 3.1).

    Attributes
    ----------
    counts : ndarray
        ``(k,)`` samples within ``threshold`` standard deviations of each mean.
    covered : int
        Modes holding at least ``min_fraction`` of their fair share ``n / k``.
    high_quality : float
        Fraction of samples within ``threshold`` standard deviations of some mean.
    """

    counts: IntArray
    covered: int
    high_quality: float


@dataclass(frozen=True)
class UnrolledGradient:
    """The generator gradient through ``K`` unrolled discriminator steps.

    Attributes
    ----------
    grads : tuple of ndarray
        One gradient per generator parameter, in ``parameters()`` order.
    surrogate_loss : float
        The generator loss against the unrolled discriminator.
    first_order : tuple of ndarray
        The same gradient without the term through the unrolled steps.
    """

    grads: tuple[Array, ...]
    surrogate_loss: float
    first_order: tuple[Array, ...]


@dataclass(frozen=True)
class DivergenceEstimate:
    """A variational lower bound on an f-divergence (Nguyen et al. 2010; Nowozin et al. 2016).

    Attributes
    ----------
    divergence : str
        Name of the f-divergence.
    estimate : float
        ``E_P[T] - E_Q[f*(T)]`` on held-out samples after training ``T``.
    history : ndarray
        The training-batch bound at every step.
    """

    divergence: str
    estimate: float
    history: Array


@dataclass(frozen=True)
class GameTrajectory:
    """A two-player game's parameters along an optimizer's path, and its local dynamics.

    Attributes
    ----------
    path : ndarray
        ``(steps + 1, 2)``: the generator parameter, then the discriminator parameter.
    eigenvalues : ndarray
        Complex eigenvalues of the Jacobian of the continuous-time update field at the
        equilibrium ``(0, 0)``; it is locally stable when every real part is negative.
    """

    path: Array
    eigenvalues: npt.NDArray[np.complex128]

    @property
    def distance(self) -> Array:
        """Euclidean distance of every iterate to the equilibrium ``(0, 0)``.

        Returns
        -------
        ndarray
            ``sqrt(x**2 + y**2)`` along ``path``, shape ``(steps + 1,)``, the starting
            point first.
        """
        return np.asarray(np.hypot(self.path[:, 0], self.path[:, 1]))


@dataclass(frozen=True)
class ParallelLines:
    """Divergences between two parallel line segments (Arjovsky et al. 2017, Example 1).

    Attributes
    ----------
    theta : ndarray
        Horizontal offsets of the second segment.
    wasserstein, jensen_shannon, kl, total_variation : ndarray
        Each distance at every offset (``kl`` is ``inf`` away from zero).
    """

    theta: Array
    wasserstein: Array
    jensen_shannon: Array
    kl: Array
    total_variation: Array


@dataclass(frozen=True)
class PMResult:
    """A predictability-minimization run (Schmidhuber 1992).

    Attributes
    ----------
    codes : ndarray
        ``(n, m)`` code units in ``(0, 1)`` on the evaluation inputs.
    prediction_error : ndarray
        ``(steps,)`` mean squared error of the predictors.
    reconstruction_error : ndarray
        ``(steps,)`` mean squared reconstruction error of the decoder.
    """

    codes: Array
    prediction_error: Array
    reconstruction_error: Array


@dataclass(frozen=True)
class TranslationResult:
    """A paired image-to-image training run (Isola et al. 2017).

    Attributes
    ----------
    l1 : ndarray
        ``(steps,)`` L1 distance between translation and target.
    d_losses, g_losses : ndarray
        ``(steps,)`` adversarial losses (zero when the GAN weight is zero).
    outputs : ndarray
        Translations of the evaluation inputs, ``(n, C, H, W)``.
    """

    l1: Array
    d_losses: Array
    g_losses: Array
    outputs: Array


@dataclass(frozen=True)
class CycleResult:
    """An unpaired CycleGAN run (Zhu et al. 2017).

    Attributes
    ----------
    cycle : ndarray
        ``(steps,)`` cycle-consistency loss ``|F(G(x)) - x| + |G(F(y)) - y|``.
    g_losses : ndarray
        ``(steps,)`` adversarial losses of both generators.
    translated : ndarray
        ``G`` applied to the evaluation inputs of domain X.
    reconstructed : ndarray
        ``F(G(x))`` on the same inputs.
    """

    cycle: Array
    g_losses: Array
    translated: Array
    reconstructed: Array


@dataclass(frozen=True)
class VQGANResult:
    """A vector-quantized autoencoder run, with or without the adversarial term.

    Attributes
    ----------
    reconstruction : ndarray
        ``(steps,)`` L1 reconstruction error.
    codebook_usage : ndarray
        ``(K,)`` how often each code is chosen on the evaluation inputs.
    outputs : ndarray
        Reconstructions of the evaluation inputs.
    """

    reconstruction: Array
    codebook_usage: IntArray
    outputs: Array


@dataclass(frozen=True)
class ProgressiveResult:
    """A progressive-growing run (Karras et al. 2018).

    Attributes
    ----------
    d_losses, g_losses : ndarray
        ``(steps,)`` losses over all phases.
    resolution : ndarray
        ``(steps,)`` side of the images trained at each step.
    alpha : ndarray
        ``(steps,)`` fade-in weight of the newest block (1 when stable).
    samples : tuple of ndarray
        Samples on a fixed latent batch at the end of each resolution's phase,
        ``(n, C, r, r)`` for each ``r``.
    """

    d_losses: Array
    g_losses: Array
    resolution: IntArray
    alpha: Array
    samples: tuple[Array, ...]


@dataclass(frozen=True)
class DomainAdaptation:
    """A classifier trained on one domain and adapted to another.

    Attributes
    ----------
    network : ~generativeaikit.neural.Module
        The trained :class:`DomainAdversarialNet`.
    label_losses : ndarray
        ``(steps,)`` cross-entropy of the source labels.
    domain_losses : ndarray
        ``(steps,)`` cross-entropy of the domain classifier; ``log 2`` when it cannot tell
        the two domains apart.
    """

    network: nn.Module
    label_losses: Array
    domain_losses: Array

    def predict(self, x: npt.ArrayLike) -> IntArray:
        """Most likely label of each input.

        Parameters
        ----------
        x : array_like
            ``(N, d)`` inputs from either domain.

        Returns
        -------
        ndarray
            ``(N,)`` labels.
        """
        with nn.no_grad():
            logits = self.network(nn.Tensor(np.asarray(x, dtype=float)))
        return np.asarray(logits.data.argmax(axis=1), dtype=np.int64)


@dataclass(frozen=True)
class InfoGANResult:
    """The record of one InfoGAN run.

    Attributes
    ----------
    d_losses, g_losses : ndarray
        ``(steps,)`` adversarial losses of the discriminator and the generator.
    information : ndarray
        ``(steps,)`` lower bound on the mutual information of code and sample, in nats.
    samples : ndarray
        ``(n, d)`` samples drawn after training.
    codes : ndarray
        ``(n,)`` code of each sample.
    """

    d_losses: Array
    g_losses: Array
    information: Array
    samples: Array
    codes: IntArray


@dataclass(frozen=True)
class ImitationResult:
    """A policy trained by generative adversarial imitation learning.

    Attributes
    ----------
    policy : ndarray
        ``(S, A)`` action probabilities, one row per state.
    occupancy : ndarray
        ``(S, A)`` discounted distribution of the state-action pairs the policy visits.
    divergences : ndarray
        ``(steps + 1,)`` Jensen-Shannon divergence between the expert's occupancy and the
        policy's, in nats, before training and after each update.
    """

    policy: Array
    occupancy: Array
    divergences: Array


@dataclass(frozen=True)
class BiGANResult:
    """The losses of one BiGAN run.

    Attributes
    ----------
    d_losses : ndarray
        ``(steps,)`` cross-entropy of the pair discriminator; ``2 log 2`` when it guesses.
    ge_losses : ndarray
        ``(steps,)`` loss of the generator and the encoder together.
    """

    d_losses: Array
    ge_losses: Array
