"""Visual question answering (Antol et al., 2015): one model, any question about an image.
Its lasting lesson is about the questions: when some answers are more common than others,
a model can score well without looking (Goyal et al., 2017).
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.datasets import COLOURS, SHAPES
from generativeaikit.multimodal.core.base import FloatArray, ImageText, IntArray, OpenQuestions
from generativeaikit.multimodal.systems.pairs import POSITIONS, SIZES

__all__ = [
    "ANSWERS",
    "VQANet",
    "ask_open_questions",
    "open_vqa_accuracy",
    "question_text",
    "train_open_vqa",
]

#: The twelve possible answers, which are six colours, two sizes and four positions.
ANSWERS: tuple[str, ...] = (*COLOURS, *SIZES, *POSITIONS)

_OPTIONS = np.array([len(COLOURS), len(SIZES), len(POSITIONS)])
_FIRST = np.array([0, len(COLOURS), len(COLOURS) + len(SIZES)])


def ask_open_questions(
    data: ImageText, n: int, bias: float = 0.0, shift: int = 0, seed: int = 0
) -> OpenQuestions:
    """Ask for the colour, size or position of the shape in an image.

    With a ``bias``, answers follow the kind of prior found in photographs, where most
    bananas are yellow: each shape has a favourite colour, size and position.

    Parameters
    ----------
    data : ImageText
        The images to ask about.
    n : int
        Number of questions.
    bias : float, default 0.0
        Probability that the answer is the favourite; otherwise it is uniform over all the
        answers to that question.
    shift : int, default 0
        Which answers are the favourites. Shape ``s`` prefers option ``s + shift``, modulo
        the number of options, so a different ``shift`` gives a world with other habits.
    seed : int, default 0
        Seed of the questions.

    Returns
    -------
    OpenQuestions
        The questions and their answers.

    Raises
    ------
    ValueError
        ``data`` has no image with one of the answers drawn.

    Examples
    --------
    >>> from generativeaikit.multimodal import image_text
    >>> q = ask_open_questions(image_text(500, seed=0), 4, seed=0)
    >>> q.answer.shape
    (4,)
    """
    _validation.integer(n, "n", 1)
    _validation.probability(bias, "bias")
    _validation.integer(shift, "shift", 0)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    kind = rng.integers(0, 3, n)
    shape = rng.integers(0, len(SHAPES), n)
    options = _OPTIONS[kind]
    favourite = (shape + shift) % options
    option = np.where(rng.random(n) < bias, favourite, rng.integers(0, options))
    values = np.stack([data.colour, data.size, data.position])
    index = np.zeros(n, dtype=np.int64)
    for key in np.unique(np.stack([kind, shape, option]), axis=1).T:
        ask = (kind == key[0]) & (shape == key[1]) & (option == key[2])
        images = np.flatnonzero((data.shape == key[1]) & (values[key[0]] == key[2]))
        if len(images) == 0:
            raise ValueError("data has no image for one of the answers; use more images")
        index[ask] = rng.choice(images, int(ask.sum()))
    return OpenQuestions(index, kind, shape, _FIRST[kind] + option)


def question_text(questions: OpenQuestions, i: int) -> str:
    """Write out one question.

    Parameters
    ----------
    questions : OpenQuestions
        The questions.
    i : int
        Which one.

    Returns
    -------
    str
        For example ``"what colour is the cross?"``.

    Examples
    --------
    >>> one = np.array([0])
    >>> question_text(OpenQuestions(one, one, one, one), 0)
    'what colour is the circle?'
    """
    ask = ("what colour is", "what size is", "where is")[int(questions.kind[i])]
    return f"{ask} the {SHAPES[int(questions.shape[i])]}?"


class VQANet(nn.Module):
    """Multiply features of the image by features of the question, then pick an answer.

    Parameters
    ----------
    in_dim : int, default 192
        Numbers per flattened image.
    hidden : int, default 64
        Width of both feature vectors.
    look : bool, default True
        With ``False`` the image is ignored, which leaves the question-only baseline.
    seed : int, default 0
        Seed of the initial weights.

    References
    ----------
    Antol, S., Agrawal, A., Lu, J., Mitchell, M., Batra, D., Zitnick, C. L. and Parikh, D.
    (2015). VQA: visual question answering. ICCV, 2425-2433.

    Examples
    --------
    >>> from generativeaikit.multimodal import image_text
    >>> d = image_text(500, seed=0)
    >>> VQANet(hidden=8)(d.pixels, ask_open_questions(d, 4, seed=0)).shape
    (4, 12)
    """

    def __init__(
        self, in_dim: int = 192, hidden: int = 64, look: bool = True, seed: int = 0
    ) -> None:
        super().__init__()
        _validation.integer(hidden, "hidden", 1)
        _validation.seed(seed)
        rng = np.random.default_rng(seed)
        self.look = look
        self.image = nn.MLP([in_dim, 2 * hidden, hidden], "relu", rng=rng)
        self.question = nn.MLP([3 + len(SHAPES), 2 * hidden, hidden], "relu", rng=rng)
        self.head = nn.MLP([hidden, hidden, len(ANSWERS)], "relu", rng=rng)

    def forward(self, pixels: FloatArray, questions: OpenQuestions) -> nn.Tensor:
        """Score the twelve answers to each question.

        Parameters
        ----------
        pixels : numpy.ndarray
            ``(n, in_dim)`` flattened images, which ``questions.index`` points into.
        questions : OpenQuestions
            ``m`` questions.

        Returns
        -------
        Tensor
            ``(m, 12)`` logits.
        """
        words = np.concatenate(
            [np.eye(3)[questions.kind], np.eye(len(SHAPES))[questions.shape]], axis=1
        )
        x = nn.tanh(self.question(nn.Tensor(words)))
        if self.look:
            x = x * nn.tanh(self.image(nn.Tensor(pixels[questions.index])))
        out: nn.Tensor = self.head(x)
        return out


def _take(q: OpenQuestions, b: IntArray) -> OpenQuestions:
    return OpenQuestions(q.index[b], q.kind[b], q.shape[b], q.answer[b])


def train_open_vqa(
    model: VQANet,
    pixels: FloatArray,
    questions: OpenQuestions,
    steps: int = 500,
    batch: int = 128,
    lr: float = 3e-3,
    seed: int = 0,
) -> nn.TrainResult:
    """Train on question-answer pairs with cross-entropy and Adam.

    Parameters
    ----------
    model : VQANet
        Trained in place.
    pixels : numpy.ndarray
        ``(n, in_dim)`` flattened images.
    questions : OpenQuestions
        The training questions.
    steps : int, default 500
        Adam steps.
    batch : int, default 128
        Questions per step, drawn with replacement.
    lr : float, default 0.003
        Learning rate.
    seed : int, default 0
        Seed of the batches.

    Returns
    -------
    TrainResult
        The record of the run.
    """

    def loss_fn(m: nn.Module, b: IntArray) -> nn.Tensor:
        return nn.cross_entropy(m(pixels, _take(questions, b)), questions.answer[b])

    opt = nn.Adam(model.parameters(), lr=lr)
    n = len(questions.answer)
    return nn.train(
        model, lambda r: r.integers(0, n, batch), loss_fn, opt, steps, seed, log_every=steps
    )


def open_vqa_accuracy(model: VQANet, pixels: FloatArray, questions: OpenQuestions) -> float:
    """Fraction of questions whose best-scoring answer is right.

    Parameters
    ----------
    model : VQANet
        The model.
    pixels : numpy.ndarray
        ``(n, in_dim)`` flattened images.
    questions : OpenQuestions
        The questions to grade.

    Returns
    -------
    float
        The accuracy. Always answering at random among the options of each question gives
        1/3 on balanced questions.
    """
    with nn.no_grad():
        best = np.argmax(model(pixels, questions).data, axis=1)
    return float(np.mean(best == questions.answer))
