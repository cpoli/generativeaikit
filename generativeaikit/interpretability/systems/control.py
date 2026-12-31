"""Control tasks for probes (Hewitt and Liang 2019).

A probe that predicts a property well may have found it in the representation, or may have
learned it by itself. A control task gives every word a random label: only memorizing can
solve it. *Selectivity*, the accuracy on the real property minus that on the control, tells
the two apart.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.interpretability.core.base import FloatArray, IntArray, Selectivity
from generativeaikit.interpretability.systems.transformer import HookedTransformer

__all__ = ["control_labels", "probe_selectivity", "train_word_model", "word_corpus"]

N_WORDS, N_CLASSES, LENGTH = 200, 4, 12


def word_corpus(n: int, rng: np.random.Generator | int = 0) -> tuple[IntArray, IntArray]:
    """Sentences over 200 words, each of one of four hidden classes.

    The class of a word is followed by the next class 85% of the time and by each other one
    5% of the time; the word itself is uniform within its class.

    Parameters
    ----------
    n : int
        Number of sentences.
    rng : numpy.random.Generator or int, default 0
        Generator, or its seed.

    Returns
    -------
    sentences : numpy.ndarray of int
        ``(n, 12)`` words.
    classes : numpy.ndarray of int
        ``(200,)`` class of each word, the same for every seed.

    Examples
    --------
    >>> sentences, classes = word_corpus(3)
    >>> sentences.shape, classes.shape
    ((3, 12), (200,))
    """
    _validation.integer(n, "n", minimum=1)
    gen = np.random.default_rng(rng)
    order = np.random.default_rng(0).permutation(N_WORDS)
    members = order.reshape(N_CLASSES, -1)
    classes = np.empty(N_WORDS, dtype=np.int64)
    classes[members] = np.arange(N_CLASSES)[:, None]
    steps = np.where(gen.random((n, LENGTH)) < 0.85, 1, gen.choice([0, 2, 3], (n, LENGTH)))
    steps[:, 0] = gen.integers(0, N_CLASSES, n)
    states = steps.cumsum(axis=1) % N_CLASSES
    sentences: IntArray = members[states, gen.integers(0, members.shape[1], (n, LENGTH))]
    return sentences, classes


def train_word_model(steps: int = 400, lr: float = 5e-3, seed: int = 0) -> HookedTransformer:
    """Train a one-layer transformer to predict the next word of :func:`word_corpus`.

    It never sees the classes; they help it only because they set which words come next.

    Parameters
    ----------
    steps : int, default 400
        Optimizer steps, on fresh batches of 64 sentences.
    lr : float, default 0.005
        Learning rate of AdamW.
    seed : int, default 0
        Seed of the initial weights and the sentences.

    Returns
    -------
    HookedTransformer
        The trained model, with 32-dimensional activations.
    """
    _validation.integer(steps, "steps", minimum=1)
    model = HookedTransformer(N_WORDS, 32, 1, 2, LENGTH, seed=seed)
    opt = nn.AdamW(list(model.parameters()), lr=lr)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        words, _ = word_corpus(64, rng)
        logits = model(words[:, :-1]).reshape(-1, N_WORDS)
        loss = nn.cross_entropy(logits, words[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def control_labels(n_types: int, n_classes: int, seed: int = 0) -> IntArray:
    """One random label per word type, the same wherever the word occurs.

    Parameters
    ----------
    n_types : int
        Number of word types.
    n_classes : int
        Number of labels.
    seed : int, default 0
        Seed of the labels.

    Returns
    -------
    numpy.ndarray of int
        ``(n_types,)`` labels.

    Examples
    --------
    >>> control_labels(6, 2).shape
    (6,)
    """
    _validation.integer(n_types, "n_types", minimum=1)
    _validation.integer(n_classes, "n_classes", minimum=2)
    out: IntArray = np.random.default_rng(seed).integers(0, n_classes, n_types)
    return out


def _accuracy(
    x: FloatArray, y: IntArray, x_test: FloatArray, y_test: IntArray, hidden: int, seed: int
) -> float:
    n_classes = int(max(np.max(y), np.max(y_test))) + 1
    sizes = [x.shape[1], hidden, n_classes] if hidden else [x.shape[1], n_classes]
    probe = nn.MLP(sizes, activation="relu", rng=seed)
    opt = nn.AdamW(list(probe.parameters()), lr=1e-2, weight_decay=1e-3)
    rng = np.random.default_rng(seed)
    for _ in range(400):
        i = rng.integers(0, len(x), 256)
        loss = nn.cross_entropy(probe(nn.Tensor(x[i])), y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with nn.no_grad():
        return float((probe(nn.Tensor(x_test)).data.argmax(axis=1) == y_test).mean())


def probe_selectivity(
    features: FloatArray,
    words: IntArray,
    test_features: FloatArray,
    test_words: IntArray,
    labels: IntArray,
    hidden: int = 0,
    seed: int = 0,
) -> Selectivity:
    """Train one probe on the real labels and one on a control task, and compare them.

    Parameters
    ----------
    features : numpy.ndarray
        ``(n, d)`` activations to train on, one row per word occurrence.
    words : numpy.ndarray of int
        ``(n,)`` word type of each row.
    test_features : numpy.ndarray
        ``(m, d)`` activations of other occurrences.
    test_words : numpy.ndarray of int
        ``(m,)`` word type of each test row.
    labels : numpy.ndarray of int
        ``(n_types,)`` real label of each word type.
    hidden : int, default 0
        Hidden ReLU units of the probe; 0 makes it linear.
    seed : int, default 0
        Seed of the control labels, the probes and their batches.

    Returns
    -------
    Selectivity
        Test accuracies on the real labels and on the control.
    """
    _validation.integer(hidden, "hidden", minimum=0)
    mean, std = features.mean(axis=0), features.std(axis=0) + 1e-8
    x, x_test = (features - mean) / std, (test_features - mean) / std
    control = control_labels(len(labels), int(np.max(labels)) + 1, seed)
    task, memorized = (
        _accuracy(x, y[words], x_test, y[test_words], hidden, seed) for y in (labels, control)
    )
    return Selectivity(task=task, control=memorized)
