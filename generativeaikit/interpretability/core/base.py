"""Frozen result dataclasses shared by :mod:`generativeaikit.interpretability`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = [
    "ActivationCache",
    "AdversarialAttention",
    "AttributionGraph",
    "CausalTrace",
    "DictionaryStats",
    "FeatureVisualization",
    "GrokRun",
    "PatchingResult",
    "Probe",
    "Selectivity",
    "ShapleyValues",
    "SurrogateFit",
    "TCAVResult",
    "TunedLens",
]

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class ActivationCache:
    """Activations recorded by :func:`~generativeaikit.interpretability.run_with_cache`.

    Attributes
    ----------
    names : tuple of str
        The cached module names, in request order.
    arrays : mapping
        ``{name: array}``; index the cache itself, ``cache[name]``.
    """

    names: tuple[str, ...]
    arrays: Mapping[str, FloatArray]

    def __getitem__(self, name: str) -> FloatArray:
        return self.arrays[name]

    def __contains__(self, name: object) -> bool:
        return name in self.arrays


@dataclass(frozen=True)
class ShapleyValues:
    """Feature attributions that sum to ``value(all) - base_value``.

    Attributes
    ----------
    values : ndarray
        Shape ``(m,)``.
        One attribution per feature (segment).
    base_value : float
        The score with every feature replaced by the baseline.
    """

    values: FloatArray
    base_value: float


@dataclass(frozen=True)
class SurrogateFit:
    """A local linear surrogate ``intercept + coef @ z`` fitted by LIME.

    Attributes
    ----------
    coef : ndarray
        Shape ``(m,)``.
        One coefficient per feature (segment): the effect of keeping it.
    intercept : float
        The surrogate's score with every feature dropped.
    score : float
        Weighted :math:`R^2` of the fit on the sampled coalitions.
    """

    coef: FloatArray
    intercept: float
    score: float


@dataclass(frozen=True)
class Probe:
    """A linear softmax probe on standardized features.

    Attributes
    ----------
    weight : ndarray
        Shape ``(d, c)`` or ``(d, k, c)``.
        ``k`` probes (one per label column) of ``c`` classes.
    bias : ndarray
        Shape ``(c,)`` or ``(k, c)``.
    mean, std : ndarray
        Shape ``(d,)``.
        The standardization fitted on the training features.
    """

    weight: FloatArray
    bias: FloatArray
    mean: FloatArray
    std: FloatArray

    def predict(self, features: FloatArray) -> IntArray:
        """The most likely class of each row.

        Parameters
        ----------
        features : numpy.ndarray
            ``(n, d)`` features on their original scale; they are standardized here.

        Returns
        -------
        numpy.ndarray of int
            ``(n,)`` classes, or ``(n, k)`` for ``k`` probes.
        """
        x = (np.asarray(features, dtype=float) - self.mean) / self.std
        logits = np.tensordot(x, self.weight, axes=(-1, 0)) + self.bias
        out: IntArray = np.argmax(logits, axis=-1)
        return out


@dataclass(frozen=True)
class TunedLens:
    """Affine translators ``h @ weights[l] + biases[l]`` from each layer to the last.

    Attributes
    ----------
    weights : ndarray
        Shape ``(L, d, d)``.
    biases : ndarray
        Shape ``(L, d)``.
    """

    weights: FloatArray
    biases: FloatArray


@dataclass(frozen=True)
class TCAVResult:
    """TCAV scores of a concept and of random-vs-random CAVs.

    Attributes
    ----------
    scores : ndarray
        Shape ``(r,)``.
        One score per random set the concept was contrasted with.
    null : ndarray
        Shape ``(r,)``.
        Scores of CAVs between random sets; the concept matters if ``scores`` differ.
    """

    scores: FloatArray
    null: FloatArray


@dataclass(frozen=True)
class PatchingResult:
    """The metric after patching each activation from a source into a target run.

    Attributes
    ----------
    names : tuple of str
        The patched hook points.
    effects : ndarray
        Shape ``(len(names), T)``, or ``(len(names), 1)`` when whole activations are patched.
        The metric with that activation (at that position) patched. From
        :func:`~generativeaikit.interpretability.patch_heads`, ``(L, H)``: one column per head.
    clean, corrupt : float
        The metric on the source and on the unpatched target run.
    """

    names: tuple[str, ...]
    effects: FloatArray
    clean: float
    corrupt: float

    @property
    def normalized(self) -> FloatArray:
        """The effects rescaled so that 0 is the unpatched target run and 1 the source run.

        ``(effects - corrupt) / (clean - corrupt)``, with the shape of ``effects``.
        """
        out: FloatArray = (self.effects - self.corrupt) / (self.clean - self.corrupt)
        return out


@dataclass(frozen=True)
class CausalTrace:
    """Causal tracing: the target probability restored per (hook point, position).

    Attributes
    ----------
    names : tuple of str
        The restored hook points.
    effects : ndarray
        Shape ``(len(names), T)``.
        Mean target probability with that clean activation restored in a noised run.
    clean, corrupt : float
        Target probability of the clean and of the noised run.
    """

    names: tuple[str, ...]
    effects: FloatArray
    clean: float
    corrupt: float


@dataclass(frozen=True)
class GrokRun:
    """A grokking run with its accuracy curves and Fourier progress measures.

    Attributes
    ----------
    model : ModularMLP
        The trained model.
    steps : ndarray of int
        Shape ``(n_log,)``.
        The logged steps.
    train_loss, test_loss, train_accuracy, test_accuracy : ndarray
        Shape ``(n_log,)``.
        Mean cross-entropy (nats) and accuracy (0 to 1) on the training and held-out pairs.
    restricted_loss, excluded_loss : ndarray
        Shape ``(n_log,)``.
        The progress measures: the loss with only the key frequencies, and without them.
    frequency_norms : ndarray
        Shape ``(n_log, (p - 1) / 2)``.
        The embedding's norm at each frequency.
    key_frequencies : ndarray of int
        Shape ``(n_key,)``.
        The final embedding's strongest frequencies.
    """

    model: Any
    steps: IntArray
    train_loss: FloatArray
    test_loss: FloatArray
    train_accuracy: FloatArray
    test_accuracy: FloatArray
    restricted_loss: FloatArray
    excluded_loss: FloatArray
    frequency_norms: FloatArray
    key_frequencies: IntArray


@dataclass(frozen=True)
class DictionaryStats:
    """How well a sparse dictionary reconstructs its targets.

    Attributes
    ----------
    mse : float
        Mean squared reconstruction error per entry.
    l0 : float
        Mean number of active latents per input.
    explained_variance : float
        ``1 - mse / var(target)``.
    dead_fraction : float
        Latents that never fire on the data.
    """

    mse: float
    l0: float
    explained_variance: float
    dead_fraction: float


@dataclass(frozen=True)
class AttributionGraph:
    """A linear attribution graph of one prompt through a transcoder replacement model.

    Attributes
    ----------
    labels : tuple of str
        One per node: ``"emb@t"``, ``"L{l}F{j}@t"`` (a transcoder feature),
        ``"err L{l}@t"`` and finally ``"logit"``.
    kinds : tuple of str
        ``"input"``, ``"feature"``, ``"error"`` or ``"output"`` per node.
    activations : ndarray
        Shape ``(N,)``.
        Feature activations (0 for the other nodes).
    adjacency : ndarray
        Shape ``(N, N)``.
        ``adjacency[target, source]``: the direct effect of the source on the target's
        pre-activation (or the logit), ``grad * value`` with everything else frozen.
    values : ndarray
        Shape ``(N,)``.
        Each node's pre-activation (the logit for the output, 0 for leaves).
    baseline : ndarray
        Shape ``(N,)``.
        The same quantities with every leaf zeroed, so that
        ``values = baseline + adjacency.sum(axis=1)`` exactly.
    """

    labels: tuple[str, ...]
    kinds: tuple[str, ...]
    activations: FloatArray
    adjacency: FloatArray
    values: FloatArray
    baseline: FloatArray


@dataclass(frozen=True)
class AdversarialAttention:
    """Attention distributions that differ from the model's yet give the same output.

    Attributes
    ----------
    original, adversarial : ndarray
        Shape ``(B, T)``.
        The model's attention and the optimized alternative.
    jsd : ndarray
        Shape ``(B,)``.
        Jensen-Shannon divergence between them (natural log, at most ``log 2``).
    output_change : ndarray
        Shape ``(B,)``.
        ``|p'(y=1) - p(y=1)|`` when the alternative is injected.
    """

    original: FloatArray
    adversarial: FloatArray
    jsd: FloatArray
    output_change: FloatArray


@dataclass(frozen=True)
class FeatureVisualization:
    """An image found by :func:`~generativeaikit.interpretability.maximize_activation`.

    Attributes
    ----------
    image : ndarray
        Shape ``(H, W, channels)``.
        Pixels in ``[0, 1]``.
    activation : float
        Activation of the unit on the image, without the penalty.
    roughness : float
        Sum of squared differences between neighbouring pixels.
    """

    image: FloatArray
    activation: float
    roughness: float


@dataclass(frozen=True)
class Selectivity:
    """A probe's accuracy on a real property and on a control task.

    Attributes
    ----------
    task : float
        Test accuracy on the real labels.
    control : float
        Test accuracy on random labels, one per word type.
    """

    task: float
    control: float

    @property
    def selectivity(self) -> float:
        """``task - control``: how much of the accuracy is not memorizing."""
        return self.task - self.control
