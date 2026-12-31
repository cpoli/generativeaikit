"""Object hallucination (Rohrbach et al., 2018) and its test by polling, POPE (Li et al.,
2023): ask "is there a fork in the image?" about objects that are there and objects that are
not, and choose the absent ones to be tempting.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.multimodal.core.base import (
    BoolArray,
    FloatArray,
    IntArray,
    PollScores,
    Scenes,
)

__all__ = [
    "OBJECTS",
    "ObjectPoller",
    "co_occurrence",
    "object_scenes",
    "poll_scores",
    "pope_questions",
    "train_poller",
]

#: The objects of a scene, in pairs that usually appear together.
OBJECTS: tuple[str, ...] = ("plate", "fork", "desk", "lamp", "road", "car", "sofa", "cat")

_ANCHOR = (0.6, 0.45, 0.35, 0.25)
_ICONS = np.random.default_rng(3).random((len(OBJECTS), 4, 4, 3)).round()


def object_scenes(n: int, together: float = 0.9, noise: float = 0.5, seed: int = 0) -> Scenes:
    """Images of a few objects, where plates come with forks and roads with cars.

    The first object of each pair in ``OBJECTS`` appears with probability 0.6, 0.45, 0.35
    and 0.25. Each object is a fixed 4 by 4 icon in a random cell of a 3 by 3 grid. Images
    without any object are drawn again.

    Parameters
    ----------
    n : int
        Number of images.
    together : float, default 0.9
        Probability of the second object of a pair when the first is there; when it is not,
        the probability is ``1 - together``.
    noise : float, default 0.5
        Standard deviation of the pixel noise. The icons have pixels of 0 and 1.
    seed : int, default 0
        Seed of the scenes and noise.

    Returns
    -------
    Scenes
        The images and the objects in each.

    Examples
    --------
    >>> s = object_scenes(5, seed=0)
    >>> s.images.shape, s.present.shape
    ((5, 12, 12, 3), (5, 8))
    """
    _validation.integer(n, "n", 1)
    _validation.probability(together, "together")
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    present = np.zeros((n, len(OBJECTS)), dtype=bool)
    todo = np.arange(n)
    while len(todo):
        first = rng.random((len(todo), 4)) < _ANCHOR
        second = rng.random((len(todo), 4)) < np.where(first, together, 1 - together)
        present[todo, 0::2], present[todo, 1::2] = first, second
        todo = todo[~present[todo].any(axis=1)]
    images = noise * rng.standard_normal((n, 12, 12, 3))
    for i in range(n):
        objects = np.flatnonzero(present[i])
        for o, cell in zip(objects, rng.permutation(9)[: len(objects)], strict=True):
            r, c = 4 * (cell // 3), 4 * (cell % 3)
            images[i, r : r + 4, c : c + 4] += _ICONS[o]
    return Scenes(images, present)


def co_occurrence(present: BoolArray) -> FloatArray:
    """How often two objects share an image.

    Parameters
    ----------
    present : numpy.ndarray
        ``(n, k)`` boolean presence of each object.

    Returns
    -------
    numpy.ndarray
        ``(k, k)`` fraction of the images with the row object that also have the column
        object; 0 for an object that never appears.

    Examples
    --------
    >>> co_occurrence(np.array([[1, 1], [1, 0]], dtype=bool))
    array([[1. , 0.5],
           [1. , 1. ]])
    """
    p = np.asarray(present, dtype=np.float64)
    both = p.T @ p
    return np.asarray(both / np.maximum(np.diag(both)[:, None], 1.0), dtype=np.float64)


def pope_questions(
    scenes: Scenes, strategy: str = "random", per_image: int = 2, seed: int = 0
) -> tuple[IntArray, IntArray, IntArray]:
    """Balanced yes/no questions: as many about absent objects as about present ones.

    Parameters
    ----------
    scenes : Scenes
        The images. Object frequencies are counted on them.
    strategy : str, default "random"
        How to choose absent objects: ``"random"``, ``"popular"`` (the most frequent over
        all images) or ``"adversarial"`` (those that most often accompany an object in the
        image).
    per_image : int, default 2
        Questions of each kind per image, fewer when the image has fewer present or absent
        objects.
    seed : int, default 0
        Seed of the random choices.

    Returns
    -------
    image : numpy.ndarray
        ``(m,)`` image of each question.
    object : numpy.ndarray
        ``(m,)`` object asked about, an index into ``OBJECTS``.
    answer : numpy.ndarray
        ``(m,)`` 1 when the object is there, else 0.

    Raises
    ------
    ValueError
        Unknown strategy.

    References
    ----------
    Li, Y., Du, Y., Zhou, K., Wang, J., Zhao, W. X. and Wen, J.-R. (2023). Evaluating object
    hallucination in large vision-language models. EMNLP, 292-305.

    Examples
    --------
    >>> image, obj, answer = pope_questions(object_scenes(50, seed=0), "popular")
    >>> float(answer.mean())
    0.5
    """
    if strategy not in ("random", "popular", "adversarial"):
        raise ValueError("strategy must be 'random', 'popular' or 'adversarial'")
    _validation.integer(per_image, "per_image", 1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    frequency = scenes.present.mean(axis=0)
    together = co_occurrence(scenes.present)
    rows: list[tuple[int, int, int]] = []
    for i, here in enumerate(scenes.present):
        yes, no = np.flatnonzero(here), np.flatnonzero(~here)
        m = min(per_image, len(yes), len(no))
        if strategy == "random":
            score = rng.random(len(no))
        elif strategy == "popular":
            score = frequency[no]
        else:
            score = together[yes][:, no].max(axis=0)
        rows += [(i, int(o), 1) for o in rng.permutation(yes)[:m]]
        rows += [(i, int(o), 0) for o in no[np.argsort(-score, kind="stable")[:m]]]
    out = np.array(rows, dtype=np.int64).reshape(-1, 3)
    return out[:, 0], out[:, 1], out[:, 2]


class ObjectPoller(nn.Module):
    """Answer "is there a ... in the image?" for every object at once.

    Parameters
    ----------
    hidden : int, default 128
        Width of the hidden layer.
    seed : int, default 0
        Seed of the initial weights.

    Examples
    --------
    >>> ObjectPoller(hidden=8)(object_scenes(2, seed=0).images).shape
    (2, 8)
    """

    def __init__(self, hidden: int = 128, seed: int = 0) -> None:
        super().__init__()
        _validation.integer(hidden, "hidden", 1)
        _validation.seed(seed)
        rng = np.random.default_rng(seed)
        self.net = nn.MLP([432, hidden, len(OBJECTS)], "relu", rng=rng)

    def forward(self, images: FloatArray) -> nn.Tensor:
        """Score every object in every image.

        Parameters
        ----------
        images : numpy.ndarray
            ``(n, 12, 12, 3)`` images.

        Returns
        -------
        Tensor
            ``(n, 8)`` log-odds of "yes".
        """
        out: nn.Tensor = self.net(nn.Tensor(images.reshape(len(images), -1)))
        return out


def train_poller(
    model: ObjectPoller,
    scenes: Scenes,
    steps: int = 600,
    batch: int = 128,
    lr: float = 2e-3,
    seed: int = 0,
) -> nn.TrainResult:
    """Train on every yes/no question of each image, with binary cross-entropy and Adam.

    Parameters
    ----------
    model : ObjectPoller
        Trained in place.
    scenes : Scenes
        The training images.
    steps : int, default 600
        Adam steps.
    batch : int, default 128
        Images per step, drawn with replacement.
    lr : float, default 0.002
        Learning rate.
    seed : int, default 0
        Seed of the batches.

    Returns
    -------
    TrainResult
        The record of the run.
    """
    target = scenes.present.astype(np.float64)

    def loss_fn(m: nn.Module, b: IntArray) -> nn.Tensor:
        z = m(scenes.images[b])
        loss: nn.Tensor = (nn.softplus(z) - z * nn.Tensor(target[b])).mean()
        return loss

    opt = nn.Adam(model.parameters(), lr=lr)
    n = len(target)
    return nn.train(
        model, lambda r: r.integers(0, n, batch), loss_fn, opt, steps, seed, log_every=steps
    )


def poll_scores(said_yes: IntArray, answer: IntArray) -> PollScores:
    """Grade yes/no answers the way POPE does.

    Parameters
    ----------
    said_yes : numpy.ndarray
        ``(m,)`` 1 or true where the model said yes.
    answer : numpy.ndarray
        ``(m,)`` 1 where the object is there. Both answers must occur.

    Returns
    -------
    PollScores
        Accuracy, precision, recall, F1, share of "yes" and hallucination rate.

    Raises
    ------
    ValueError
        The shapes differ, or the right answer is always the same.

    Examples
    --------
    >>> s = poll_scores(np.array([1, 1, 1, 0]), np.array([1, 1, 0, 0]))
    >>> s.accuracy, s.recall, s.hallucination_rate
    (0.75, 1.0, 0.5)
    """
    yes = np.asarray(said_yes).astype(bool)
    true = np.asarray(answer).astype(bool)
    if yes.shape != true.shape or true.all() or not true.any():
        raise ValueError("said_yes and answer must match in shape, with both answers present")
    hits = float((yes & true).sum())
    return PollScores(
        accuracy=float((yes == true).mean()),
        precision=hits / float(yes.sum()) if yes.any() else float("nan"),
        recall=hits / float(true.sum()),
        f1=2 * hits / float(yes.sum() + true.sum()),
        yes_rate=float(yes.mean()),
        hallucination_rate=float(yes[~true].mean()),
    )
