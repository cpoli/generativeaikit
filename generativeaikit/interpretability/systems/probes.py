"""Reading what a representation encodes: linear probes, the logit lens and the tuned lens.

A probe (Alain and Bengio 2016) is a small classifier trained on frozen activations; high
accuracy means the information is linearly *decodable* there, not that the model uses it.
The logit lens (nostalgebraist 2020) decodes every layer's residual stream with the
model's own final norm and unembedding; the tuned lens (Belrose et al. 2023) first maps
each layer with a learned affine *translator*.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.interpretability.core.base import FloatArray, IntArray, Probe, TunedLens
from generativeaikit.interpretability.systems.hooks import run_with_cache
from generativeaikit.interpretability.systems.transformer import HookedTransformer

__all__ = [
    "fit_tuned_lens",
    "logit_lens",
    "probe_accuracy",
    "residual_streams",
    "train_probe",
    "tuned_lens",
]


def train_probe(
    features: FloatArray,
    labels: IntArray,
    n_classes: int,
    steps: int = 200,
    lr: float = 0.05,
    weight_decay: float = 0.0,
    seed: int = 0,
) -> Probe:
    """Full-batch softmax regression of ``labels`` on standardized ``features``.

    Parameters
    ----------
    features : ndarray
        Shape ``(n, d)``.
    labels : ndarray of int
        Shape ``(n,)`` or ``(n, k)``.
        One label, or ``k`` labels per row (one probe per column, trained jointly, as for
        the 36 squares of an Othello board); ``-1`` marks a label to ignore.
    n_classes : int

    Examples
    --------
    >>> import numpy as np
    >>> x = np.array([[0.0], [1.0], [2.0], [3.0]])
    >>> p = train_probe(x, np.array([0, 0, 1, 1]), 2, steps=100, lr=0.5)
    >>> probe_accuracy(p, x, np.array([0, 0, 1, 1]))
    1.0
    """
    x = _validation.array(np.asarray(features, dtype=float), "features", ndim=2)
    y = np.asarray(labels, dtype=np.int64)
    y2 = y[:, None] if y.ndim == 1 else y
    _validation.integer(n_classes, "n_classes", minimum=2)
    _validation.integer(steps, "steps", minimum=1)
    mean, std = x.mean(axis=0), x.std(axis=0) + 1e-8
    xs = nn.Tensor((x - mean) / std)
    rng = np.random.default_rng(seed)
    k = y2.shape[1]
    w = nn.Tensor(rng.normal(0.0, 0.01, (x.shape[1], k * n_classes)), requires_grad=True)
    b = nn.Tensor(np.zeros(k * n_classes), requires_grad=True)
    opt = nn.AdamW([w, b], lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        logits = (xs @ w + b).reshape(-1, n_classes)
        loss = nn.cross_entropy(logits, y2.reshape(-1), ignore_index=-1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    weight: FloatArray = w.data.reshape(x.shape[1], k, n_classes)
    bias: FloatArray = b.data.reshape(k, n_classes)
    if y.ndim == 1:
        weight, bias = weight[:, 0], bias[0]
    return Probe(weight=weight, bias=bias, mean=mean, std=std)


def probe_accuracy(probe: Probe, features: FloatArray, labels: IntArray) -> float:
    """Accuracy of ``probe`` on the labels that are not ``-1``."""
    y = np.asarray(labels)
    pred = probe.predict(np.asarray(features, dtype=float))
    keep = y >= 0
    return float((pred[keep] == y[keep]).mean())


def residual_streams(model: HookedTransformer, ids: IntArray) -> FloatArray:
    """The residual stream before block 0 and after every block: ``(L + 1, B, T, d)``.

    Examples
    --------
    >>> import numpy as np
    >>> m = HookedTransformer(5, 8, 2, 2, 4, seed=0)
    >>> residual_streams(m, np.zeros((1, 3), dtype=int)).shape
    (3, 1, 3, 8)
    """
    names = ["blocks.0.hook_resid_pre"]
    names += [f"blocks.{i}.hook_resid_post" for i in range(model.n_layers)]
    with nn.no_grad():
        _, cache = run_with_cache(model, ids, names=names)
    return np.stack([cache[n] for n in names])


def _decode(model: HookedTransformer, streams: FloatArray) -> FloatArray:
    with nn.no_grad():
        return model.unembed_residual(nn.Tensor(streams)).data


def logit_lens(model: HookedTransformer, ids: IntArray) -> FloatArray:
    """Logits ``(L + 1, B, T, n_out)`` from decoding each residual stream directly.

    The last entry is the model's own output.

    Examples
    --------
    >>> import numpy as np
    >>> m = HookedTransformer(5, 8, 2, 2, 4, seed=0)
    >>> ids = np.zeros((1, 3), dtype=int)
    >>> bool(np.allclose(logit_lens(m, ids)[-1], m(ids).data))
    True
    """
    return _decode(model, residual_streams(model, ids))


def fit_tuned_lens(
    model: HookedTransformer, ids: IntArray, mask: np.ndarray | None = None, ridge: float = 1e-3
) -> TunedLens:
    """Fit an affine translator per layer from its residual to the final residual.

    Belrose et al. train the translators to minimize the KL divergence to the final
    logits; this version fits them by ridge-regularized least squares in the residual
    space, which is closed form and gives the same picture on small models.

    Parameters
    ----------
    mask : ndarray of bool, optional
        Shape ``(B, T)``.
        Positions to fit on (for example, inside a game).
    """
    streams = residual_streams(model, ids)
    keep = np.ones(streams.shape[1:3], dtype=bool) if mask is None else np.asarray(mask, bool)
    final = streams[-1][keep]
    weights, biases = [], []
    for layer in streams[:-1]:
        h = layer[keep]
        design = np.hstack([h, np.ones((len(h), 1))])
        gram = design.T @ design + ridge * np.eye(design.shape[1])
        beta = np.linalg.solve(gram, design.T @ final)
        weights.append(beta[:-1])
        biases.append(beta[-1])
    return TunedLens(weights=np.stack(weights), biases=np.stack(biases))


def tuned_lens(model: HookedTransformer, lens: TunedLens, ids: IntArray) -> FloatArray:
    """Logits ``(L + 1, B, T, n_out)`` with each layer translated first (the last untouched)."""
    streams = residual_streams(model, ids)
    moved = [s @ w + b for s, w, b in zip(streams[:-1], lens.weights, lens.biases, strict=True)]
    return _decode(model, np.stack([*moved, streams[-1]]))
