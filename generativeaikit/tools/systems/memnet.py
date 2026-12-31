"""End-to-end memory networks on bAbI-style stories.

A memory network stores each sentence of a story as a memory slot and answers a question
by soft attention over the slots, several times (hops) in a row. The end-to-end version
(MemN2N) makes the attention differentiable so the whole model trains from
question-answer pairs alone, without being told which sentences support the answer.

References
----------
J. Weston, S. Chopra and A. Bordes, "Memory networks", *ICLR*, 2015 (arXiv:1410.3916,
2014).
S. Sukhbaatar, A. Szlam, J. Weston and R. Fergus, "End-to-end memory networks",
*NeurIPS*, 2015.
J. Weston, A. Bordes, S. Chopra, A. M. Rush, B. van Merriënboer, A. Joulin and
T. Mikolov, "Towards AI-complete question answering: a set of prerequisite toy tasks",
arXiv:1502.05698, 2015.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation, neural
from generativeaikit.neural import Tensor
from generativeaikit.tools.core.base import FloatArray, IntArray, StoryTask
from generativeaikit.tools.utils import as_rng

__all__ = ["MemN2N", "memn2n_accuracy", "story_task", "train_memn2n"]

_PEOPLE = ("mary", "john", "sandra", "daniel")
_PLACES = ("kitchen", "garden", "office", "hallway", "bathroom")
_OBJECTS = ("apple", "football", "milk")
_VOCAB = ("<pad>", *_PEOPLE, "moved", "got", *_PLACES, *_OBJECTS, "where", "is")


def story_task(
    n: int, hops: int = 1, n_sentences: int = 6, seed: int | np.random.Generator = 0
) -> StoryTask:
    """``n`` stories of people moving between rooms, with a question each.

    ``hops=1`` is bAbI task 1 ("single supporting fact"): *where is mary?* is answered
    by mary's last move. ``hops=2`` is task 2 ("two supporting facts"): *where is the
    milk?* needs the sentence where someone got the milk and that person's last move.

    Parameters
    ----------
    n : int
        Number of stories, at least 1.
    hops : int, default 1
        Supporting facts per question, 1 or 2.
    n_sentences : int, default 6
        Sentences per story, at least ``hops + 1``.
    seed : int or numpy.random.Generator, default 0
        Seed of the stories.

    Returns
    -------
    StoryTask
        The stories, questions, answers and supporting sentences.

    Examples
    --------
    >>> t = story_task(1, hops=2, seed=3)
    >>> t.decode(t.questions[0]), t.decode(t.answers)
    ('where is football', 'office')
    """
    _validation.integer(n, "n", minimum=1)
    if hops not in (1, 2):
        raise ValueError("hops must be 1 or 2")
    _validation.integer(n_sentences, "n_sentences", minimum=hops + 1)
    rng = as_rng(seed)
    w = {s: i for i, s in enumerate(_VOCAB)}
    stories = np.zeros((n, n_sentences, 3), dtype=np.int64)
    questions = np.zeros((n, 3), dtype=np.int64)
    answers = np.zeros(n, dtype=np.int64)
    supporting = np.zeros((n, hops), dtype=np.int64)
    i = 0
    while i < n:
        where: dict[str, tuple[int, str]] = {}
        holder: dict[str, tuple[int, str]] = {}
        for s in range(n_sentences):
            person = _PEOPLE[rng.integers(len(_PEOPLE))]
            free = [o for o in _OBJECTS if o not in holder]
            if hops == 2 and free and rng.random() < 0.3:
                obj = free[rng.integers(len(free))]
                holder[obj] = (s, person)
                stories[i, s] = (w[person], w["got"], w[obj])
            else:
                place = _PLACES[rng.integers(len(_PLACES))]
                where[person] = (s, place)
                stories[i, s] = (w[person], w["moved"], w[place])
        if hops == 1:
            person = sorted(where)[rng.integers(len(where))]
            questions[i] = (w["where"], w["is"], w[person])
            answers[i] = w[where[person][1]]
            supporting[i] = (where[person][0],)
        else:
            ok = [o for o, (_, p) in holder.items() if p in where]
            if not ok:
                continue
            obj = sorted(ok)[rng.integers(len(ok))]
            got, person = holder[obj]
            questions[i] = (w["where"], w["is"], w[obj])
            answers[i] = w[where[person][1]]
            supporting[i] = (where[person][0], got)
        i += 1
    return StoryTask(stories, questions, answers, supporting, _VOCAB)


class MemN2N(neural.Module):
    """End-to-end memory network with adjacent weight tying (Sukhbaatar et al., sec. 2.2).

    Embeddings :math:`E_0, \\dots, E_K` serve every role: hop ``k`` reads memories with
    :math:`A_k = E_{k-1}` and outputs :math:`C_k = E_k`, the question is embedded with
    :math:`B = E_0`, and the answer layer is :math:`E_K^\\top`. A sentence is the sum of
    its word embeddings plus a learned temporal encoding indexed by how many sentences
    ago it was written. Each hop adds the attention-weighted output to the controller
    state: :math:`u^{k+1} = u^k + \\sum_i p_i c_i` with :math:`p = \\mathrm{softmax}(u^k
    \\cdot m_i)`.

    Parameters
    ----------
    vocab_size : int
        Number of word ids, the pad included.
    max_sentences : int
        Longest story the temporal encoding covers.
    dim : int, default 20
        Embedding width.
    hops : int, default 2
        Memory reads before answering, at least 1.
    seed : int, default 0
        Seed of the initial weights.
    """

    def __init__(
        self, vocab_size: int, max_sentences: int, dim: int = 20, hops: int = 2, seed: int = 0
    ) -> None:
        super().__init__()
        _validation.integer(hops, "hops", minimum=1)
        self.hops = hops
        self.E = [neural.Embedding(vocab_size, dim, rng=seed + k, std=0.3) for k in range(hops + 1)]
        self.T = [
            neural.Embedding(max_sentences, dim, rng=seed + 100 + k, std=0.3)
            for k in range(hops + 1)
        ]

    def _memories(self, k: int, stories: IntArray) -> Tensor:
        mask = (stories != 0)[..., None].astype(np.float64)
        ago = np.arange(stories.shape[1])[::-1].copy()
        out: Tensor = neural.sum(self.E[k](stories) * mask, axis=2) + self.T[k](ago)
        return out

    def _run(self, stories: IntArray, questions: IntArray) -> tuple[Tensor, list[FloatArray]]:
        empty = (stories == 0).all(-1)
        u = neural.sum(self.E[0](questions) * (questions != 0)[..., None].astype(float), axis=1)
        attention = []
        for k in range(1, self.hops + 1):
            m, c = self._memories(k - 1, stories), self._memories(k, stories)
            scores = neural.sum(m * neural.reshape(u, (u.shape[0], 1, u.shape[1])), axis=-1)
            p = neural.softmax(neural.masked_fill(scores, empty, -1e9), axis=-1)
            attention.append(p.data)
            o = neural.sum(c * neural.reshape(p, (*p.shape, 1)), axis=1)
            u = u + o
        logits = neural.matmul(u, neural.transpose(self.E[self.hops].weight))
        return logits, attention

    def forward(self, stories: IntArray, questions: IntArray) -> Tensor:
        """``(B, V)`` answer logits.

        Parameters
        ----------
        stories : ndarray
            Word ids, shape ``(B, S, W)``; ``0`` pads.
        questions : ndarray
            Word ids, shape ``(B, W)``.

        Returns
        -------
        Tensor
            One logit per vocabulary word for each question.
        """
        return self._run(stories, questions)[0]

    def attention(self, stories: IntArray, questions: IntArray) -> FloatArray:
        """``(hops, B, S)`` attention over the sentences at each hop.

        Parameters
        ----------
        stories : ndarray
            Word ids, shape ``(B, S, W)``; ``0`` pads.
        questions : ndarray
            Word ids, shape ``(B, W)``.

        Returns
        -------
        ndarray
            Weights that sum to 1 over the sentences.
        """
        with neural.no_grad():
            return np.stack(self._run(stories, questions)[1])


def train_memn2n(
    task: StoryTask,
    hops: int = 2,
    steps: int = 300,
    dim: int = 20,
    batch: int = 32,
    lr: float = 1e-2,
    seed: int = 0,
) -> MemN2N:
    """Train a :class:`MemN2N` on ``task`` with Adam and the answer cross-entropy.

    Parameters
    ----------
    task : StoryTask
        The training stories, from :func:`story_task`.
    hops : int, default 2
        Memory reads of the model.
    steps : int, default 300
        Optimisation steps.
    dim : int, default 20
        Embedding width.
    batch : int, default 32
        Stories per step.
    lr : float, default 1e-2
        Learning rate.
    seed : int, default 0
        Seed of the initial weights and of the batches.

    Returns
    -------
    MemN2N
        The trained model.
    """
    model = MemN2N(len(task.vocab), task.stories.shape[1], dim, hops, seed)
    n = len(task.answers)
    neural.train(
        model,
        lambda rng: rng.integers(n, size=batch),
        lambda m, b: neural.cross_entropy(
            model(task.stories[b], task.questions[b]), task.answers[b]
        ),
        neural.Adam(model.parameters(), lr=lr),
        steps=steps,
        seed=seed,
        log_every=max(steps, 1),
    )
    model.eval()
    return model


def memn2n_accuracy(model: MemN2N, task: StoryTask) -> float:
    """Fraction of questions answered correctly.

    Parameters
    ----------
    model : MemN2N
        The model to test.
    task : StoryTask
        Test stories; they must share the training vocabulary.

    Returns
    -------
    float
        Accuracy in ``[0, 1]``.

    Examples
    --------
    >>> train, test = story_task(500, seed=0), story_task(200, seed=1)
    >>> model = train_memn2n(train, hops=1, steps=200)
    >>> memn2n_accuracy(model, test) > 0.9
    True
    """
    with neural.no_grad():
        pred = model(task.stories, task.questions).data.argmax(-1)
    return float(np.mean(pred == task.answers))
