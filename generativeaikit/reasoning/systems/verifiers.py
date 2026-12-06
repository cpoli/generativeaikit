"""Sampling many solutions and choosing one: self-consistency, verifiers, process rewards.

* Self-consistency (Wang et al. 2022): sample several reasoning paths and take a majority
  vote over their final answers.
* Outcome verifiers (Cobbe et al. 2021): train a model to predict, from the problem and a
  sampled solution, whether the final answer is right; rerank samples by its score.
* Process reward models (Lightman et al. 2023): label each step instead, and score a
  solution by the product of its step probabilities.

Correctness always comes from ``datasets.verify``; step labels come from the scratchpad
format, where every step ``u+v+c=s`` can be checked against the true column.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation, neural
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.datasets import verify
from generativeaikit.reasoning.core.base import BestOfN, SelfConsistency
from generativeaikit.reasoning.systems.formats import (
    VOCAB,
    encode,
    final_answer,
    scratchpad_steps,
    true_steps,
)
from generativeaikit.reasoning.systems.lm import complete, make_lm

__all__ = [
    "SampledSolutions",
    "ScoreModel",
    "ScoreTargets",
    "best_of_n",
    "majority_vote",
    "outcome_targets",
    "process_targets",
    "sample_solutions",
    "score_solutions",
    "self_consistency",
    "train_scorer",
]

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
    BoolArray = npt.NDArray[np.bool_]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    FloatArray = IntArray = BoolArray = np.ndarray

# the verifier score is the logit of "#" minus that of "|", two tokens no completion uses
_YES, _NO = VOCAB.index("#"), VOCAB.index("|")


@dataclass(frozen=True)
class SampledSolutions:
    """``n`` sampled completions for each of ``P`` problems.

    Attributes
    ----------
    problems : tuple of str
        The ``P`` prompts.
    completions : tuple of tuple of str
        ``P`` tuples of ``n`` completions.
    correct
        ``(P, n)`` whether each completion's final answer is right.
    """

    problems: tuple[str, ...]
    completions: tuple[tuple[str, ...], ...]
    correct: BoolArray


def sample_solutions(
    model: neural.TinyGPT,
    problems: Sequence[str],
    n: int,
    temperature: float = 1.0,
    max_new: int = 40,
    seed: int = DEFAULT_SEED,
) -> SampledSolutions:
    """Sample ``n`` completions per problem and check each with ``datasets.verify``.

    Examples
    --------
    >>> from generativeaikit.reasoning.systems.lm import make_lm
    >>> s = sample_solutions(make_lm(seed=0), ["1+2="], n=3, max_new=4, seed=0)
    >>> s.correct.shape
    (1, 3)
    """
    _validation.integer(n, "n", 1)
    flat = [p for p in problems for _ in range(n)]
    out = complete(model, flat, max_new=max_new, temperature=temperature, seed=seed)
    grouped = tuple(tuple(out[i * n : (i + 1) * n]) for i in range(len(problems)))
    correct = np.array([[verify(c, p) for c in g] for p, g in zip(problems, grouped, strict=True)])
    return SampledSolutions(tuple(problems), grouped, correct.reshape(len(problems), n))


def majority_vote(completions: Sequence[str]) -> str:
    """The most common final answer; ties go to the answer seen first.

    Examples
    --------
    >>> majority_vote(["[..]12.", "13.", "[.]13.", "12."])
    '12'
    """
    if not completions:
        raise ValueError("need at least one completion")
    answers = [final_answer(c) for c in completions]
    counts = Counter(answers)
    best = max(counts.values())
    return next(a for a in answers if counts[a] == best)


def self_consistency(
    model: neural.TinyGPT,
    problems: Sequence[str],
    ks: Sequence[int],
    temperature: float = 0.8,
    max_new: int = 40,
    seed: int = DEFAULT_SEED,
) -> SelfConsistency:
    """Accuracy of majority voting over the first ``k`` samples, for each ``k``.

    Returns
    -------
    SelfConsistency
        Vote accuracy per ``k``, the mean single-sample accuracy and greedy accuracy.
    """
    ks = sorted({int(k) for k in ks})
    if not ks or ks[0] < 1:
        raise ValueError("ks must be positive")
    samples = sample_solutions(model, problems, ks[-1], temperature, max_new, seed)
    greedy = complete(model, problems, max_new=max_new)
    vote = [
        np.mean(
            [
                verify(majority_vote(g[:k]) + ".", p)
                for p, g in zip(problems, samples.completions, strict=True)
            ]
        )
        for k in ks
    ]
    return SelfConsistency(
        ks=np.array(ks),
        vote_accuracy=np.array(vote),
        sample_accuracy=float(samples.correct.mean()),
        greedy_accuracy=float(
            np.mean([verify(c, p) for c, p in zip(greedy, problems, strict=True)])
        ),
    )


class ScoreModel(neural.Module):
    """A language model read as a verifier: one logit per position.

    The score at each position is the difference of the logits of two otherwise unused
    tokens, ``"#"`` and ``"|"``, so a verifier can start from the generator's
    weights (:meth:`from_generator`), as Cobbe et al. (2021) do.

    Examples
    --------
    >>> model = ScoreModel(d_model=16, n_layers=1, n_heads=2, context=8, seed=0)
    >>> model(np.zeros((2, 5), dtype=np.int64)).shape
    (2, 5)
    """

    def __init__(
        self,
        d_model: int = 32,
        n_layers: int = 2,
        n_heads: int = 4,
        context: int = 48,
        seed: int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        self.lm = make_lm(d_model, n_layers, n_heads, context, seed)

    @classmethod
    def from_generator(cls, generator: neural.TinyGPT) -> ScoreModel:
        """A verifier initialised with a copy of ``generator``'s weights.

        Examples
        --------
        >>> gen = make_lm(d_model=16, n_layers=1, n_heads=2, context=8, seed=3)
        >>> v = ScoreModel.from_generator(gen)
        >>> bool((v.lm.state_dict()["tok.weight"] == gen.state_dict()["tok.weight"]).all())
        True
        """
        c = generator.config
        model = cls(c.d_model, c.n_layers, c.n_heads, c.context)
        model.lm.load_state_dict({k: v.copy() for k, v in generator.state_dict().items()})
        return model

    def forward(self, ids: IntArray) -> neural.Tensor:
        """Logits ``(B, T)`` that each prefix belongs to a correct solution."""
        z = self.lm(ids)
        out: neural.Tensor = z[:, :, _YES] - z[:, :, _NO]
        return out


@dataclass(frozen=True)
class ScoreTargets:
    """Padded texts with binary labels at chosen positions.

    Attributes
    ----------
    tokens
        ``(N, T)`` ids of ``problem + completion``, padded with ``"."``.
    labels
        ``(N, T)`` 1 or 0 where supervised, -1 elsewhere.
    """

    tokens: IntArray
    labels: IntArray


def _pack(texts: Sequence[str], rows: Sequence[dict[int, int]]) -> ScoreTargets:
    width = max(map(len, texts))
    tokens = np.full((len(texts), width), VOCAB.index("."), dtype=np.int64)
    labels = np.full((len(texts), width), -1, dtype=np.int64)
    for i, (text, row) in enumerate(zip(texts, rows, strict=True)):
        tokens[i, : len(text)] = encode(text)
        for t, y in row.items():
            labels[i, t] = y
    return ScoreTargets(tokens, labels)


def _flat(samples: SampledSolutions) -> list[tuple[str, str, bool]]:
    return [
        (p, c, bool(ok))
        for p, group, oks in zip(
            samples.problems, samples.completions, samples.correct, strict=True
        )
        for c, ok in zip(group, oks, strict=True)
    ]


def outcome_targets(samples: SampledSolutions) -> ScoreTargets:
    """Every completion position labelled with the solution's final correctness (Cobbe).

    Examples
    --------
    >>> s = SampledSolutions(("1+2=",), (("3.",),), np.array([[True]]))
    >>> outcome_targets(s).labels.tolist()
    [[-1, -1, -1, -1, 1, 1]]
    """
    texts, rows = [], []
    for p, c, ok in _flat(samples):
        texts.append(p + c)
        rows.append({t: int(ok) for t in range(len(p), len(p) + len(c))})
    return _pack(texts, rows)


def process_targets(samples: SampledSolutions) -> ScoreTargets:
    """Labels at the end of every scratchpad step and at the final ``"."`` (Lightman).

    A step is good when it equals the true step for its column and every earlier step
    was good; the final position is labelled with the answer's correctness and is also
    bad after a bad step.

    Examples
    --------
    >>> s = SampledSolutions(("17+5=",), (("[7+5+0=12,1+0+1=3]22.",),), np.array([[True]]))
    >>> t = process_targets(s)
    >>> [int(y) for y in t.labels[0] if y >= 0]
    [1, 0, 0]
    """
    texts, rows = [], []
    for p, c, ok in _flat(samples):
        truth = true_steps(p)
        row: dict[int, int] = {}
        good, pos = True, len(p) + 1
        for i, step in enumerate(scratchpad_steps(c)):
            pos += len(step)
            good = good and i < len(truth) and step == truth[i]
            if pos < len(p) + len(c):
                row[pos] = int(good)
            pos += 1
        row[len(p) + len(c) - 1] = int(good and ok)
        texts.append(p + c)
        rows.append(row)
    return _pack(texts, rows)


def _bce(model: neural.Module, batch: ScoreTargets) -> neural.Tensor:
    z = model(batch.tokens)
    keep = batch.labels >= 0
    logits = neural.stack([neural.Tensor(np.zeros(z.shape)), z], axis=-1)[keep]
    return neural.cross_entropy(logits, batch.labels[keep])


def train_scorer(
    model: ScoreModel,
    targets: ScoreTargets,
    steps: int,
    batch: int = 64,
    lr: float = 3e-3,
    seed: int = DEFAULT_SEED,
) -> neural.TrainResult:
    """Fit the per-position logits to the labels with binary cross-entropy.

    Examples
    --------
    >>> s = SampledSolutions(("1+2=",), (("3.", "4."),), np.array([[True, False]]))
    >>> model = ScoreModel(d_model=16, n_layers=1, n_heads=2, context=8, seed=0)
    >>> len(train_scorer(model, outcome_targets(s), steps=3, batch=2).losses)
    3
    """
    _validation.integer(batch, "batch", 1)

    def draw(rng: np.random.Generator) -> ScoreTargets:
        rows = rng.integers(0, len(targets.tokens), size=batch)
        return ScoreTargets(targets.tokens[rows], targets.labels[rows])

    opt = neural.AdamW(model.parameters(), lr=lr)
    return neural.train(
        model,
        draw,
        _bce,
        opt,
        steps,
        seed=seed,
        log_every=min(50, steps),
        schedule=lambda t: neural.cosine(t, lr, steps, warmup=min(50, steps // 10)),
        clip=1.0,
    )


def score_solutions(
    model: ScoreModel, samples: SampledSolutions, kind: Literal["outcome", "process"]
) -> FloatArray:
    """``(P, n)`` scores: the final probability (outcome) or the product over steps (process)."""
    if kind not in ("outcome", "process"):
        raise ValueError(f"kind must be 'outcome' or 'process', not {kind!r}")
    targets = process_targets(samples) if kind == "process" else outcome_targets(samples)
    with neural.no_grad():
        p = 1.0 / (1.0 + np.exp(-model(targets.tokens).data))
    if kind == "process":
        scores = np.where(targets.labels >= 0, np.log(p + 1e-12), 0.0).sum(axis=1)
    else:
        last = (targets.labels >= 0).cumsum(axis=1).argmax(axis=1)
        scores = np.log(p[np.arange(len(p)), last] + 1e-12)
    return np.asarray(scores.reshape(samples.correct.shape))


def best_of_n(
    samples: SampledSolutions,
    ns: Sequence[int],
    scores: dict[str, FloatArray] | None = None,
) -> BestOfN:
    """Accuracy of each selection rule over the first ``n`` samples, for each ``n``.

    ``random`` is the mean accuracy of one sample, ``majority`` the vote of
    :func:`majority_vote`, ``oracle`` whether any sample is right (pass@n), and each entry
    of ``scores`` picks the highest-scoring sample.
    """
    ns = sorted({int(n) for n in ns})
    if not ns or ns[0] < 1 or ns[-1] > samples.correct.shape[1]:
        raise ValueError("each n must be between 1 and the number of samples")
    correct = samples.correct
    rules: dict[str, list[float]] = {"random": [], "majority": [], "oracle": []}
    picked: dict[str, list[float]] = {name: [] for name in scores or {}}
    for n in ns:
        rules["random"].append(float(correct[:, :n].mean()))
        rules["oracle"].append(float(correct[:, :n].any(axis=1).mean()))
        rules["majority"].append(
            float(
                np.mean(
                    [
                        verify(majority_vote(g[:n]) + ".", p)
                        for p, g in zip(samples.problems, samples.completions, strict=True)
                    ]
                )
            )
        )
        for name, s in (scores or {}).items():
            best = s[:, :n].argmax(axis=1)
            picked[name].append(float(correct[np.arange(len(correct)), best].mean()))
    return BestOfN(
        ns=np.array(ns),
        accuracy={k: np.array(v) for k, v in {**rules, **picked}.items()},
    )
