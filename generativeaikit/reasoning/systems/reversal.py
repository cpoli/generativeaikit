"""The reversal curse: learning "A is B" does not teach "B is A" (Berglund et al. 2023).

Every name is paired with one description. A tiny transformer reads all the facts from
name to description, and only half of them from description to name, so it has seen that
facts can be reversed. The other half is then asked backwards, once from the weights and
once with the forward fact in the prompt.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation, neural
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.reasoning.core.base import ReversalReport
from generativeaikit.reasoning.systems.formats import IGNORE

__all__ = ["reversal_curse"]

if TYPE_CHECKING:
    IntArray = npt.NDArray[np.int64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    IntArray = np.ndarray


def reversal_curse(
    n_facts: int = 40, tie_weights: bool = False, steps: int = 1500, seed: int = DEFAULT_SEED
) -> ReversalReport:
    """Train on facts in one direction and ask for them in the other.

    A batch mixes forward facts ``name IS description`` (half of it), reversed facts
    ``description OF name`` for the first half of the names (a quarter), and prompts that
    state a random pair forwards and then ask for it backwards (a quarter), which teach
    the model to read a fact from its context.

    Parameters
    ----------
    n_facts
        Number of facts, even.
    tie_weights
        Use one matrix for reading and for predicting a token. Untied, as here by
        default, a name seen only as an input never becomes a likely output.
    steps
        Training steps of 64 sequences.
    seed
        Seed of the pairing, the weights and the batches.

    Returns
    -------
    ReversalReport
        Accuracy in each condition and the log-probability of the right name.

    Raises
    ------
    ValueError
        An odd ``n_facts``.

    References
    ----------
    Berglund, L. et al. (2023). The reversal curse: LLMs trained on "A is B" fail to
    learn "B is A". arXiv:2309.12288.

    Examples
    --------
    >>> r = reversal_curse(4, steps=1, seed=0)
    >>> 0 <= r.backward <= 1
    True
    """
    _validation.integer(n_facts, "n_facts", 4)
    _validation.integer(steps, "steps", 1)
    if n_facts % 2:
        raise ValueError("n_facts must be even")
    half = n_facts // 2
    is_, of, stop = 2 * n_facts, 2 * n_facts + 1, 2 * n_facts + 2
    vocab = stop + 1
    names = np.arange(n_facts)
    described = n_facts + np.random.default_rng(seed).permutation(n_facts)

    def forward(a: IntArray, b: IntArray) -> IntArray:
        return np.stack([a, np.full_like(a, is_), b, np.full_like(a, stop)], axis=1)

    def backward(a: IntArray, b: IntArray) -> IntArray:
        return np.stack([b, np.full_like(a, of), a, np.full_like(a, stop)], axis=1)

    def batch(rng: np.random.Generator) -> tuple[IntArray, IntArray]:
        a, r = rng.integers(0, n_facts, 32), rng.integers(0, half, 16)
        c, d = rng.integers(0, n_facts, 16), n_facts + rng.integers(0, n_facts, 16)
        rows = np.full((64, 7), stop)
        rows[:32, :4] = forward(a, described[a])
        rows[32:48, :4] = backward(r, described[r])
        rows[48:] = np.hstack([forward(c, d), backward(c, d)[:, :3]])
        targets = np.full((64, 6), IGNORE)
        targets[:48, 1] = rows[:48, 2]
        targets[48:, 5] = rows[48:, 6]
        return rows[:, :-1], targets

    def loss(m: neural.Module, pair: tuple[IntArray, IntArray]) -> neural.Tensor:
        logits = m(pair[0])
        return neural.cross_entropy(
            logits.reshape(-1, vocab), pair[1].reshape(-1), ignore_index=IGNORE
        )

    model = neural.TinyGPT(vocab, 32, 2, 4, 6, seed=seed, tie_weights=tie_weights)
    optimizer = neural.AdamW(model.parameters(), lr=3e-3)
    neural.train(model, batch, loss, optimizer, steps, seed=seed)

    def ask(prompts: IntArray) -> tuple[IntArray, npt.NDArray[np.float64]]:
        with neural.no_grad():
            logp = neural.log_softmax(model(prompts)[:, -1]).data
        return logp.argmax(axis=1), logp

    facts = forward(names, described)
    questions = backward(names, described)[:, :2]
    said, _ = ask(facts[:, :2])
    named, logp = ask(questions)
    held = names[half:]
    read, _ = ask(np.hstack([facts, questions])[held])
    block = logp[held][:, held]
    others = block[~np.eye(half, dtype=bool)]
    return ReversalReport(
        forward=float(np.mean(said == described)),
        backward_trained=float(np.mean(named[:half] == names[:half])),
        backward=float(np.mean(named[held] == held)),
        in_context=float(np.mean(read == held)),
        logprob_right=float(np.mean(np.diag(block))),
        logprob_other=float(np.mean(others)),
    )
